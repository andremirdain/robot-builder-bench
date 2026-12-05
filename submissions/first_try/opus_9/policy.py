"""Pour one agar plate: pour arm tips the flask about its neck, lid arm lifts the lid aside to +Y.

Outline
  closed phase : pour arm grasps the flask neck, lifts 3.5 cm, tilts it about the grip to 85 deg
                 and parks it with its lip just outside the dish (+X side); lid arm grasps the lid.
  open phase   : lid up 3.5 cm and 16 cm to +Y; flask lip slides over the dish centre; tilt is
                 ramped until agar flows, then the tilt rate is servoed on the measured flow; at
                 ~22.7 mL (minus what will still run out) the flask tips back and leaves; lid goes
                 back, aligned on the base using the observed lid/base poses, and is released.
  after        : flask is carried back, set upright where it stood and released.
"""

import math
import numpy as np

S = {}

# ---------------------------------------------------------------- parameters
DT = 0.02
TH_STAGE = 86.0        # deg, tilt held before the lid opens (geometric onset estimate ~88.7)
TH_FAST_END = 87.3     # deg, fast ramp up to here, then slow
RAMP_FAST = 6.0        # deg/s
RAMP_SLOW = 4.5        # deg/s
Q_TARGET = 25.0        # mL/s
V_GOAL = 22.6          # mL into the dish
TAU_STOP = 0.12        # s of flow still expected after the stop decision
OPEN_GUARD = 3.7       # s of open time after which the pour is cut short
LIP_DX = 0.008         # lip target, +X of the dish centre (stream drifts to -X)
STAGE_LIP_DX = 0.076   # lip x offset from dish centre while parked
GZ_POUR = 0.135        # grip height while parked / pouring
LIFT = 0.035
LID_ASIDE_DY = 0.16
LID_LIFT = 0.035
RIM_R = 0.016
FLASK_H = 0.18


def glide(a, b, t, T):
    x = min(1.0, max(0.0, t / T)) if T > 0 else 1.0
    s = 3 * x * x - 2 * x * x * x
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * s


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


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
    return q / np.linalg.norm(q)


# pour tool at start: x down, y = -X (closing), z = +Y (out of the hand)
R0_POUR = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])


def R_tilt(th_deg):
    """Tool rotation with the flask tipped th toward -X (rotation about world Y by -th)."""
    a = -math.radians(th_deg)
    c, s = math.cos(a), math.sin(a)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return Ry @ R0_POUR


def low_rim_dir(up):
    ez = np.array([0.0, 0.0, 1.0])
    v = ez - np.dot(ez, up) * up
    n = np.linalg.norm(v)
    if n < 1e-6:
        return np.array([-1.0, 0.0, 0.0])
    return -v / n


def lip_from_flask(fpos, up):
    up = np.asarray(up, float)
    return np.asarray(fpos, float) + FLASK_H * up + RIM_R * low_rim_dir(up)


def lip_offset(th):
    """Lip minus grip, for a tool commanded at tilt th, using the grasp recorded in S."""
    R = R_tilt(th)
    up = R @ S["a_f"]
    up = up / np.linalg.norm(up)
    return R @ S["p_f"] + FLASK_H * up + RIM_R * low_rim_dir(up)


def grip_for_lip(lx, ly, gz, th):
    off = lip_offset(th)
    return np.array([lx - off[0], ly - off[1], gz])


def quat_cont(q, key):
    q = np.asarray(q, float)
    prev = S.get(key)
    if prev is not None and np.dot(prev, q) < 0:
        q = -q
    S[key] = q
    return q


def reset(info):
    S.clear()
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["flask_h"] = info["labware"]["flask"]["height_m"]
    S["max_open"] = info["numbers"]["max_open_s"]


def tilt_meas(up):
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def act(obs):
    t = obs["t"]
    arms, objs, liq = obs["arms"], obs["objects"], obs["liquid"]
    ptool = np.asarray(arms["pour"]["tool_pos"], float)
    ltool = np.asarray(arms["lid"]["tool_pos"], float)
    fpos = np.asarray(objs["flask"]["pos"], float)
    fup = np.asarray(objs["flask"]["up"], float)
    base = np.asarray(objs["dish_base"]["pos"], float)
    lidp = np.asarray(objs["dish_lid"]["pos"], float)
    flow = float(liq["flow_ml_s"])
    th_meas = tilt_meas(fup)

    if "init" not in S:
        S["init"] = True
        S["if"] = "flask_ml" in liq
        S.setdefault("lid_contact", 0.0338)
        S.setdefault("pour_contact", 0.0096)
        S.setdefault("skirt", 0.0075)
        S["p_start"] = ptool.copy()
        S["l_start"] = ltool.copy()
        S["l_quat"] = np.asarray(arms["lid"]["tool_quat"], float)
        S["f0"] = fpos.copy()
        S["gz0"] = float(ptool[2])
        S["dish"] = base.copy()
        S["lid_rel"] = lidp - base            # seated lid relative to base
        S["lid_grasp"] = np.array([lidp[0], lidp[1], lidp[2] + 0.6 * S["skirt"]])
        S["V0"] = float(liq["flask_ml"])
        S["ps"], S["pt0"] = "approach", 0.0
        S["ls"], S["lt0"] = "descend", 0.0
        S["th"] = 0.0
        S["corr"] = np.zeros(2)
        S["th_on"] = None
        S["open_t0"] = None
        S["pour_done"] = False
        S["lid_done"] = False

    dish = S["dish"]
    dx, dy = float(dish[0]), float(dish[1])
    f0 = S["f0"]
    gz0 = S["gz0"]
    grip_hold_p = S["pour_contact"] - 0.0056
    grip_hold_l = S["lid_contact"] - 0.004

    # ================================================================ pour arm
    ps, pe = S["ps"], t - S["pt0"]

    def pset(state):
        S["ps"], S["pt0"] = state, t

    p_pos, p_grip, th = None, 0.035, S["th"]
    grasp_pt = np.array([f0[0], f0[1], gz0])
    lifted = grasp_pt + [0.0, 0.0, LIFT]
    tilt_pt = lifted + [0.02, 0.0, 0.0]   # shifted away from the lid hand while tilting

    poured = S["V0"] - float(liq["flask_ml"])
    net = poured - float(liq["spilled_ml"])

    if ps == "approach":
        p_pos = glide(S["p_start"], grasp_pt, pe, 1.4)
        if pe >= 1.6:
            pset("close")
    elif ps == "close":
        p_pos, p_grip = grasp_pt, grip_hold_p
        if pe >= 0.6:
            pset("lift")
    elif ps == "lift":
        p_pos, p_grip = glide(grasp_pt, lifted, pe, 0.8), grip_hold_p
        if pe >= 1.1:
            Rt = q2R(arms["pour"]["tool_quat"])
            S["p_f"] = Rt.T @ (fpos - ptool)
            S["a_f"] = Rt.T @ fup
            S["lifted_cmd"] = lifted.copy()
            pset("tilt")
    elif ps == "tilt":
        th = float(glide([0.0], [TH_STAGE], pe, 2.5)[0])
        p_pos, p_grip = glide(lifted, tilt_pt, pe, 1.0), grip_hold_p
        if pe >= 2.7:
            S["stage_from"] = tilt_pt.copy()
            pset("stage")
    elif ps == "stage":
        th = TH_STAGE
        goal = grip_for_lip(dx + STAGE_LIP_DX, dy, GZ_POUR, th)
        S["stage_goal"] = goal
        p_pos, p_grip = glide(S["stage_from"], goal, pe, 1.2), grip_hold_p
        if pe >= 1.5:
            pset("wait_lid")
    elif ps == "wait_lid":
        p_pos, p_grip = grip_for_lip(dx + STAGE_LIP_DX, dy, GZ_POUR, th), grip_hold_p
        lid_y = ltool[1] - dy
        if S["ls"] in ("aside", "hold_aside") and lid_y > 0.11:
            pset("enter")
    elif ps == "enter":
        lx = float(glide([dx + STAGE_LIP_DX], [dx + LIP_DX], pe, 0.25)[0])
        if lx < dx + 0.03 and flow < 0.2:
            th = min(th + RAMP_FAST * DT, TH_FAST_END)
        p_pos, p_grip = grip_for_lip(lx, dy, GZ_POUR, th), grip_hold_p
        if pe >= 0.27:
            pset("ramp")
    elif ps in ("ramp", "pour"):
        open_el = t - S["open_t0"] if S["open_t0"] is not None else 0.0
        if ps == "ramp":
            if flow > 0.3:
                S["th_on"] = th_meas
                th = min(th, th_meas + 0.2)
                pset("pour")
            else:
                th += (RAMP_FAST if th < TH_FAST_END else RAMP_SLOW) * DT
                th = min(th, 100.0)
        else:
            rem = V_GOAL - net
            q_t = max(9.0, min(Q_TARGET, 9.0 + (Q_TARGET - 9.0) * (rem - 2.5) / 5.0))
            w = 0.8 * q_t / Q_TARGET + 0.1 * (q_t - flow)
            w = max(-3.0, min(3.0, w))
            th = min(100.0, th + w * DT)
            if net >= V_GOAL - max(flow, 0.0) * TAU_STOP:
                pset("stop")
        if S["ps"] in ("ramp", "pour") and open_el > OPEN_GUARD:
            if S["th_on"] is None:
                S["th_on"] = th_meas
            pset("stop")
        # slow correction of the lip position from the observed flask pose
        if pe > 0.0:
            lip_obs = lip_from_flask(fpos, fup)
            err = np.array([dx + LIP_DX, dy]) - lip_obs[:2]
            S["corr"] = np.clip(S["corr"] + 1.5 * DT * err, -0.015, 0.015)
        c = S["corr"]
        p_pos, p_grip = grip_for_lip(dx + LIP_DX + c[0], dy + c[1], GZ_POUR, th), grip_hold_p
    elif ps == "stop":
        th_floor = (S["th_on"] if S["th_on"] is not None else th) - 8.0
        th = max(th_floor, th - 40.0 * DT)
        c = S["corr"]
        p_pos, p_grip = grip_for_lip(dx + LIP_DX + c[0], dy + c[1], GZ_POUR, th), grip_hold_p
        th_on = S["th_on"] if S["th_on"] is not None else th_meas
        if (th_meas < th_on - 1.5 and flow < 0.05) or pe > 0.6:
            S["exit_from_lx"] = dx + LIP_DX + c[0]
            S["exit_ly"] = dy + c[1]
            pset("exit")
    elif ps == "exit":
        lx = float(glide([S["exit_from_lx"]], [dx + STAGE_LIP_DX], pe, 0.28)[0])
        ly = float(glide([S["exit_ly"]], [dy], pe, 0.28)[0])
        p_pos, p_grip = grip_for_lip(lx, ly, GZ_POUR, th), grip_hold_p
        if pe >= 0.35:
            S["pour_done"] = True
            pset("hold2")
    elif ps == "hold2":
        p_pos, p_grip = grip_for_lip(dx + STAGE_LIP_DX, dy, GZ_POUR, th), grip_hold_p
        if S["lid_done"]:
            S["ret_from"] = p_pos.copy()
            pset("ret1")
    elif ps == "ret1":
        p_pos, p_grip = glide(S["ret_from"], tilt_pt, pe, 1.2), grip_hold_p
        if pe >= 1.4:
            S["th_ret"] = th
            pset("ret2")
    elif ps == "ret2":
        th = float(glide([S["th_ret"]], [0.0], pe, 2.2)[0])
        p_pos, p_grip = tilt_pt, grip_hold_p
        if pe >= 2.5:
            # where the grip must be for the flask foot to sit 1.5 mm above where it stood
            zt = tilt_pt[2] - (fpos[2] - f0[2]) + 0.0015
            zt = min(max(zt, grasp_pt[2] - 0.006), grasp_pt[2] + 0.006)
            S["down_pt"] = np.array([grasp_pt[0], grasp_pt[1], zt])
            pset("ret3")
    elif ps == "ret3":
        th = 0.0
        p_pos, p_grip = glide(tilt_pt, S["down_pt"], pe, 1.5), grip_hold_p
        if pe >= 1.8:
            pset("release")
    elif ps == "release":
        th = 0.0
        p_pos, p_grip = S["down_pt"], 0.035
        if pe >= 0.7:
            pset("retreat")
    elif ps == "retreat":
        th = 0.0
        p_pos = glide(S["down_pt"], S["down_pt"] + [0, -0.1, 0.0], pe, 1.0)
        if pe >= 1.3:
            pset("done")
    else:
        th = 0.0
        p_pos = S["down_pt"] + [0, -0.1, 0.0]

    # early-flow safety while parked (lip not over the dish yet)
    if S["ps"] in ("tilt", "stage", "wait_lid", "enter") and flow > 0.2:
        if S["th_on"] is None:
            S["th_on"] = th_meas
        th = max(0.0, min(th, th_meas) - 3.0)
    if S["ps"] in ("stage", "wait_lid", "enter") and S["th_on"] is not None:
        th = min(th, S["th_on"] - 2.0)

    S["th"] = th
    p_quat = quat_cont(R2q(R_tilt(th)), "pq")

    # ================================================================ lid arm
    ls, le = S["ls"], t - S["lt0"]

    def lset(state):
        S["ls"], S["lt0"] = state, t

    g = S["lid_grasp"]
    up_pos = g + [0.0, 0.0, LID_LIFT]
    aside = np.array([g[0], dy + LID_ASIDE_DY, g[2] + LID_LIFT + 0.01])
    l_grip = 0.04
    if ls == "descend":
        l_pos = glide(S["l_start"], g, t, 1.3)
        if t >= 1.5:
            lset("close")
    elif ls == "close":
        l_pos, l_grip = g, grip_hold_l
        ready = S["ps"] == "wait_lid" and (
            (abs(th_meas - S["th"]) < 2.5 and np.linalg.norm(ptool - S.get("stage_goal", ptool)) < 0.012)
            or t - S["pt0"] > 1.2)
        if ready and le > 0.6:
            S["open_t0"] = t
            lset("lift")
    elif ls == "lift":
        l_pos, l_grip = glide(g, up_pos, le, 0.16), grip_hold_l
        if le >= 0.2:
            lset("aside")
    elif ls == "aside":
        l_pos, l_grip = glide(up_pos, aside, le, 0.36), grip_hold_l
        if le >= 0.36:
            lset("hold_aside")
    elif ls == "hold_aside":
        l_pos, l_grip = aside, grip_hold_l
        if le > 0.1:
            off = lidp - ltool
            S["l_off"] = off if "l_off" not in S else 0.7 * S["l_off"] + 0.3 * off
        top = lip_from_flask(fpos, fup)  # lowest rim point
        flask_top_x = (fpos + FLASK_H * fup)[0]
        clear = S["pour_done"] or (S["ps"] in ("exit", "hold2") and min(flask_top_x, top[0]) > dx + 0.047)
        if clear:
            off = S.get("l_off", np.array([0.0, 0.0, -0.6 * S["skirt"]]))
            seat_lid = base + S["lid_rel"]
            S["seat_tool"] = seat_lid - off + [0.0, 0.0, -0.0005]
            S["above_seat"] = S["seat_tool"] + [0.0, 0.0, LID_LIFT]
            S["back_from"] = aside.copy()
            lset("back")
    elif ls == "back":
        l_pos, l_grip = glide(S["back_from"], S["above_seat"], le, 0.36), grip_hold_l
        if le >= 0.40:
            lset("down")
    elif ls == "down":
        if le > 0.15:
            err = (base + S["lid_rel"] - lidp)[:2]
            S["seat_corr"] = np.clip(S.get("seat_corr", np.zeros(2)) + 2.0 * DT * err, -0.003, 0.003)
        sc = np.r_[S.get("seat_corr", np.zeros(2)), 0.0]
        l_pos, l_grip = glide(S["above_seat"], S["seat_tool"], le, 0.25) + sc, grip_hold_l
        S["seat_final"] = S["seat_tool"] + sc
        if (le >= 0.3 and obs["lid_seated"]) or le >= 0.8:
            lset("release")
    elif ls == "release":
        l_pos, l_grip = S["seat_final"], 0.04
        if le >= 0.4:
            lset("up")
    elif ls == "up":
        top_pos = S["seat_tool"] + [0.0, 0.0, 0.22]
        l_pos = glide(S["seat_tool"], top_pos, le, 1.0)
        if le >= 1.1:
            S["lid_done"] = True
            lset("parked")
    else:
        l_pos = S["seat_tool"] + [0.0, 0.0, 0.22]

    if S["ps"] == "done" and S["ls"] == "parked" and t - S["pt0"] > 0.5:
        return None

    return {"pour": {"pos": [float(v) for v in p_pos], "quat": [float(v) for v in p_quat],
                     "grip": float(p_grip)},
            "lid": {"pos": [float(v) for v in l_pos], "quat": [float(v) for v in S["l_quat"]],
                    "grip": float(l_grip)}}
