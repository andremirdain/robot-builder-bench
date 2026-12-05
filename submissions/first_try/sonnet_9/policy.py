"""Two-arm agar pour.

Plan (see report): lid arm grips lid; pour arm grips flask neck, lifts it, carries it to a
staging pose beside the dish (tilted, below pour onset); lid is lifted and moved to +Y; the flask
moves over the dish, is tilted slowly until agar flows, poured until ~20 mL has left, untilted and
withdrawn; lid is put back and released; flask is returned upright and released.
"""

import math
import numpy as np

S = {}
RIM_R = 0.0161      # radius of the circle on which the lowest rim point lies
NECK_TOP = 0.18
D2R = math.pi / 180.0


# ----------------------------------------------------------------------------- helpers
def qmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat2q(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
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


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 - 15 * x + 6 * x * x)


def seg(a, b, t, dur):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return a + (b - a) * ease(t / dur)


def rrot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def flask_pose(lip, th):
    """Tool pose (pos, quat) that puts the flask's lowest rim point at `lip` with tilt th (rad)."""
    R = rrot(th)
    c, s = math.cos(th), math.sin(th)
    pdir = np.array([-c, 0.0, -s])
    p = np.asarray(lip, float) - R @ (S["d0"] + np.array([0, 0, NECK_TOP])) - RIM_R * pdir
    q = mat2q(R @ S["Rt0"])
    if np.dot(q, S["pq_prev"]) < 0:
        q = -q
    S["pq_prev"] = q
    return p, q


def lip_from_obs(obs):
    f = obs["objects"]["flask"]
    up = np.array(f["up"], float)
    z = np.array([0, 0, 1.0])
    v = -z + np.dot(z, up) * up
    n = np.linalg.norm(v)
    pd = v / n if n > 1e-6 else np.array([-1.0, 0, 0])
    return np.array(f["pos"], float) + NECK_TOP * up + RIM_R * pd


def tilt_from_obs(obs):
    up = np.array(obs["objects"]["flask"]["up"], float)
    return math.atan2(-up[0], up[2])


# ----------------------------------------------------------------------------- reset
def reset(info):
    S.clear()
    S["lcontact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pcontact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["flame_xy"] = np.array(info["nominal"]["flame_xy"], float)


# ----------------------------------------------------------------------------- lid arm
LIFT = 0.035
LID_OUT_Y = 0.18


def lid_step(obs):
    t = obs["t"]
    a = obs["arms"]["lid"]
    if "l_init" not in S:
        S["l_init"] = True
        S["lq"] = np.array(a["tool_quat"], float)
        S["lstart"] = np.array(a["tool_pos"], float)
        lp = obs["objects"]["dish_lid"]["pos"]
        S["ldown"] = np.array([lp[0], lp[1], lp[2] + 0.6 * S["skirt"]])
        S["lstate"] = "descend"
        S["lt0"] = 0.0
        S["lid_cmd_y"] = S["lstart"][1]
    gclose = S["lcontact"] - 0.004
    st = S["lstate"]
    down = S["ldown"]
    ptool = np.array(a["tool_pos"], float)

    if st == "descend":
        pos = seg(S["lstart"], down, t, 1.2)
        grip = 0.04
        if t >= 1.3:
            S["lstate"] = "close"
            S["lt0"] = t
    elif st == "close":
        pos, grip = down, gclose
        if t - S["lt0"] > 0.7 and a["opening"] < S["lcontact"] + 0.0015 or t - S["lt0"] > 1.5:
            S["lstate"] = "wait"
    elif st == "wait":
        pos, grip = down, gclose
        if S.get("go_lid"):
            S["lstate"] = "out"
            S["lt0"] = t
            lp = np.array(obs["objects"]["dish_lid"]["pos"], float)
            S["lofs"] = ptool[:2] - lp[:2]
    elif st == "out":
        tau = t - S["lt0"]
        z = down[2] + LIFT * ease(tau / 0.3)
        y = down[1] + (LID_OUT_Y - down[1]) * ease((tau - 0.15) / 0.6)
        pos = np.array([down[0], y, z])
        grip = gclose
        if tau > 0.8:
            S["lstate"] = "hold_out"
    elif st == "hold_out":
        pos = np.array([down[0], LID_OUT_Y, down[2] + LIFT])
        grip = gclose
        if S.get("go_return"):
            S["lstate"] = "back"
            S["lt0"] = t
    elif st == "back":
        tau = t - S["lt0"]
        base = np.array(obs["objects"]["dish_base"]["pos"], float)
        tx, ty = base[0] + S["lofs"][0], base[1] + S["lofs"][1]
        S["seat_xy"] = (tx, ty)
        y = LID_OUT_Y + (ty - LID_OUT_Y) * ease(tau / 0.5)
        x = down[0] + (tx - down[0]) * ease(tau / 0.5)
        y = max(y, S.get("flask_cmd_y", -1.0) + 0.167)
        y = min(y, LID_OUT_Y)
        pos = np.array([x, y, down[2] + LIFT])
        grip = gclose
        if tau > 0.5 and abs(y - ty) < 0.004:
            S["lstate"] = "lower"
            S["lt0"] = t
    elif st == "lower":
        tau = t - S["lt0"]
        tx, ty = S["seat_xy"]
        zt = down[2] + 0.0012
        z = down[2] + LIFT + (zt - down[2] - LIFT) * ease(tau / 0.3)
        pos = np.array([tx, ty, z])
        grip = gclose
        if tau > 0.4:
            S["lstate"] = "release"
            S["lt0"] = t
    elif st == "release":
        tx, ty = S["seat_xy"]
        pos = np.array([tx, ty, down[2] + 0.0012])
        grip = 0.04
        if t - S["lt0"] > 0.5:
            S["lstate"] = "rise"
            S["lt0"] = t
            S["lt_pos"] = pos
    elif st == "rise":
        tau = t - S["lt0"]
        pos = S["lt_pos"] + np.array([0, 0, 0.08]) * ease(tau / 0.5) + np.array([0, 0.2, 0]) * ease((tau - 0.5) / 0.7)
        grip = 0.04
        if tau > 1.25:
            S["lstate"] = "end"
            S["lid_done"] = True
    else:  # end
        pos = S["lt_pos"] + np.array([0, 0.2, 0.08])
        grip = 0.04
        S["lid_finished"] = True
    S["lid_cmd_y"] = float(pos[1])
    return {"pos": pos, "quat": S["lq"], "grip": grip}


# ----------------------------------------------------------------------------- pour arm
TH_STAGE = 83.0 * D2R
TH_Z1 = 85.5 * D2R
TH_Z2 = 87.5 * D2R
TH_Z3 = 89.0 * D2R
TH_MAX = 106.0 * D2R
LIP_X = 0.352
LIP_Z = 0.125
STAGE_Y = -0.17
POURED_STOP = 21.0


def pour_step(obs):
    t = obs["t"]
    a = obs["arms"]["pour"]
    liq = obs["liquid"]
    if "p_init" not in S:
        S["p_init"] = True
        S["p0"] = np.array(a["tool_pos"], float)
        S["Rt0"] = qmat(a["tool_quat"])
        S["pq_prev"] = np.array(a["tool_quat"], float)
        fp = np.array(obs["objects"]["flask"]["pos"], float)
        S["G0"] = np.array([fp[0], fp[1], S["p0"][2]])
        S["pstate"] = "approach"
        S["pt0"] = 0.0
    gclose = S["pcontact"] - 0.004
    st = S["pstate"]
    quat = None
    grip = gclose

    if st == "approach":
        pos = seg(S["p0"], S["G0"], t, 0.9)
        grip = 0.035
        quat = np.array(a["tool_quat"], float) if t > 0.9 else None
        if t >= 1.0:
            S["pstate"] = "close"
            S["pt0"] = t
        quat = np.array(S["pq_prev"], float)
    elif st == "close":
        pos = S["G0"]
        quat = np.array(S["pq_prev"], float)
        if (t - S["pt0"] > 0.6 and a["opening"] < S["pcontact"] + 0.0015) or t - S["pt0"] > 1.2:
            S["pstate"] = "path"
            S["pt0"] = t
            fp = np.array(obs["objects"]["flask"]["pos"], float)
            S["pf0"] = fp
            S["p0g"] = np.array(a["tool_pos"], float)
            S["d0"] = fp - S["p0g"]
            S["lip0"] = fp + np.array([-RIM_R, 0, NECK_TOP])
            lip0 = S["lip0"]
            S["A0"] = lip0.copy()
            S["A1"] = lip0 + np.array([0, 0, 0.06])
            S["A2"] = np.array([lip0[0], STAGE_Y, lip0[2] + 0.06])
            S["A3"] = np.array([LIP_X, STAGE_Y, LIP_Z])
            S["Rt0"] = qmat(a["tool_quat"])
            S["pq_prev"] = np.array(a["tool_quat"], float)
    elif st == "path":
        tau = t - S["pt0"]
        d1, d2, d3 = 0.5, 0.8, 1.5
        if tau < d1:
            lip, th = seg(S["A0"], S["A1"], tau, d1), 0.0
        elif tau < d1 + d2:
            lip, th = seg(S["A1"], S["A2"], tau - d1, d2), 0.0
        else:
            u = ease((tau - d1 - d2) / d3)
            lip = S["A2"] + (S["A3"] - S["A2"]) * u
            th = TH_STAGE * u
        pos, quat = flask_pose(lip, th)
        if tau > d1 + d2 + d3:
            S["pstate"] = "stage_wait"
            S["pt0"] = t
    elif st == "stage_wait":
        pos, quat = flask_pose(S["A3"], TH_STAGE)
        if t - S["pt0"] > 0.4 and S.get("lid_ready") and liq["flow_ml_s"] < 0.01:
            S["pstate"] = "to_pour"
            S["pt0"] = t
            S["go_lid"] = True
            S["th"] = TH_STAGE
        # lid_ready is set from act()
    elif st in ("to_pour", "pour", "retreat_tilt"):
        tau = t - S["pt0"]
        dish = np.array(obs["objects"]["dish_base"]["pos"], float)
        ytarget = dish[1]
        lipobs = lip_from_obs(obs)
        y_path = STAGE_Y + (ytarget - STAGE_Y) * ease((tau - 0.1) / 0.6)
        if st != "retreat_tilt":
            y_lim = S["lid_cmd_y"] - 0.167
            y = min(y_path, max(STAGE_Y, y_lim))
            S["fy"] = y
        y = S["fy"]
        dt = 0.02
        th = S["th"]
        thobs = tilt_from_obs(obs)
        if st == "to_pour":
            if S.get("v_start") is None and y > STAGE_Y + 0.12:
                pass
            dflame = float(np.linalg.norm(lipobs[:2] - S["flame_xy"]))
            near = (abs(lipobs[1] - ytarget) < 0.03 and dflame < 0.097) or tau > 3.5
            S["bx"] = float(np.clip(S.get("bx", 0.0) + 0.5 * (LIP_X - lipobs[0]) * dt * (1.0 if y > -0.05 else 0.0), -0.02, 0.02))
            if y > -0.08 and th < TH_Z1:
                th = min(TH_Z1, th + 30 * D2R * dt)
            elif near and abs(y - ytarget) < 0.01 and th >= TH_Z1 - 1e-6:
                S["pstate"] = "pour"
                S["v_start"] = liq["flask_ml"]
                S["slow"] = True
                S["pour_t0"] = t
        if S["pstate"] == "pour":
            near = abs(lipobs[1] - ytarget) < 0.04
            poured = S["v_start"] - liq["flask_ml"]
            if S["slow"] and (liq["flow_ml_s"] > 0.2 or poured > 0.3):
                S["slow"] = False
            if not S["slow"]:
                rate = 1.2
            elif th < TH_Z2:
                rate = 10.0
            elif th < TH_Z3:
                rate = 3.0
            else:
                rate = 5.0
            th = min(th + rate * D2R * dt, thobs + 2.0 * D2R) if th >= TH_Z1 else th
            th = max(th, S["th"]) if rate > 0 else th
            if not near:
                th = min(th, TH_Z1)
            if poured >= POURED_STOP or th > TH_MAX:
                S["pstate"] = "retreat_tilt"
                S["pt0"] = t
                S["fy_start"] = y
        elif S["pstate"] == "retreat_tilt":
            th = max(TH_STAGE, th - 40 * D2R * dt)
            if th <= TH_STAGE + 1e-6 and liq["flow_ml_s"] < 0.05 or th < TH_Z1 and tau > 0.3:
                S["pstate"] = "retreat_y"
                S["pt0"] = t
                S["go_return"] = True
        S["th"] = th
        pos, quat = flask_pose(np.array([LIP_X + S.get("bx", 0.0), y, LIP_Z]), th)
        S["flask_cmd_y"] = y
    elif st == "retreat_y":
        tau = t - S["pt0"]
        y = S["fy"] + (STAGE_Y - S["fy"]) * ease(tau / 0.45)
        S["flask_cmd_y"] = y
        pos, quat = flask_pose(np.array([LIP_X + S.get("bx", 0.0), y, LIP_Z]), S["th"])
        if tau > 0.5:
            S["pstate"] = "ret_wait"
            S["pt0"] = t
    elif st == "ret_wait":
        # wait until the lid has been released and its hand is up
        pos, quat = flask_pose(S["A3"] + np.array([S.get("bx", 0.0), 0, 0]), S["th"])
        if S.get("lid_done") or t - S["pt0"] > 8.0:
            S["pstate"] = "ret1"
            S["pt0"] = t
    elif st == "ret1":
        tau = t - S["pt0"]
        u = 1 - ease(tau / 1.3)
        lip = S["A2"] + (S["A3"] - S["A2"]) * u
        pos, quat = flask_pose(lip, S["th"] * u)
        if tau > 1.35:
            S["pstate"] = "ret2"
            S["pt0"] = t
    elif st == "ret2":
        tau = t - S["pt0"]
        lip = seg(S["A2"], S["A1"], tau, 0.8)
        pos, quat = flask_pose(lip, 0.0)
        if tau > 0.85:
            S["pstate"] = "ret3"
            S["pt0"] = t
    elif st == "ret3":
        tau = t - S["pt0"]
        lip = seg(S["A1"], S["A0"] + np.array([0, 0, 0.0015]), tau, 0.8)
        pos, quat = flask_pose(lip, 0.0)
        if tau > 1.2:
            S["pstate"] = "release"
            S["pt0"] = t
    elif st == "release":
        tau = t - S["pt0"]
        pos, quat = flask_pose(S["A0"] + np.array([0, 0, 0.0015]), 0.0)
        grip = 0.035
        if tau > 0.6:
            S["pstate"] = "leave"
            S["pt0"] = t
            S["leave_from"] = pos.copy()
    elif st == "leave":
        tau = t - S["pt0"]
        pos = S["leave_from"] + np.array([0, -0.12, 0.0]) * ease(tau / 0.7)
        quat = S["pq_prev"]
        grip = 0.035
        if tau > 0.8:
            S["pstate"] = "end"
    else:
        pos = S["leave_from"] + np.array([0, -0.12, 0.0])
        quat = S["pq_prev"]
        grip = 0.035
        S["pour_finished"] = True
    if quat is None:
        quat = S["pq_prev"]
    return {"pos": pos, "quat": quat, "grip": grip}


# ----------------------------------------------------------------------------- main
def act(obs):
    t = obs["t"]
    if t > 57.0:
        return None
    # lid is "ready" when it is gripped and waiting
    if S.get("lstate") == "wait":
        S["lid_ready"] = True
    lid = lid_step(obs)
    pour = pour_step(obs)
    if S.get("pour_finished") and S.get("lid_finished"):
        return None
    return {"pour": pour, "lid": lid}
