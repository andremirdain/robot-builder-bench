"""Two-arm agar pour. See comments for the sequence."""
import math
import numpy as np

S = {}

H_HIGH = 0.34      # tool height of the pour hand while carrying / pre-tilted over the closed dish
H_POUR = 0.155     # tool height while pouring (lip about 2 cm lower)
H_UP = 0.30        # height while the tilted flask is raised away
TH_PRE = 70.0      # tilt (deg) reached with the lid still on
TH_MAX = 116.0
LIP_R = 0.017
RIM_H = 0.18
LID_LIFT = 0.02
LID_SIDE = 0.125


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qy(phi):
    return np.array([math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0])


def step_vec(cur, tgt, vmax, dt):
    d = tgt - cur
    n = float(np.linalg.norm(d))
    if n <= vmax * dt:
        return np.array(tgt, dtype=float)
    return cur + d / n * vmax * dt


def step_s(cur, tgt, rate, dt):
    d = tgt - cur
    m = rate * dt
    if abs(d) <= m:
        return tgt
    return cur + math.copysign(m, d)


def reset(info):
    S.clear()
    S["c_pour"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["c_lid"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["dt"] = info["control_dt_s"]
    S["ps"] = "approach"
    S["ls"] = "descend"
    S["init"] = False


def tilt_of(u):
    return math.degrees(math.atan2(-u[0], u[2]))


def lip_pos(F, u, th_deg):
    th = math.radians(th_deg)
    rimc = F + RIM_H * u
    w = np.array([-math.cos(th), 0.0, -math.sin(th)])
    return rimc + LIP_R * w


def act(obs):
    dt = S["dt"]
    t = obs["t"]
    ap = obs["arms"]["pour"]
    al = obs["arms"]["lid"]
    fl = obs["objects"]["flask"]
    dish = obs["objects"]["dish_base"]
    lid = obs["objects"]["dish_lid"]
    flame = np.array(obs["objects"]["flame"])
    liq = obs["liquid"]
    tool = np.array(ap["tool_pos"], dtype=float)
    ltool = np.array(al["tool_pos"], dtype=float)
    F = np.array(fl["pos"], dtype=float)
    u = np.array(fl["up"], dtype=float)
    th_m = tilt_of(u)
    lidp = np.array(lid["pos"], dtype=float)
    dishp = np.array(dish["pos"], dtype=float)

    if not S["init"]:
        S["init"] = True
        S["q0"] = np.array(ap["tool_quat"], dtype=float)
        S["lq"] = np.array(al["tool_quat"], dtype=float)
        S["pcmd"] = tool.copy()
        S["lcmd"] = ltool.copy()
        S["th"] = 0.0
        S["pgrip"] = ap["opening"]
        S["lgrip"] = 0.04
        S["F0"] = F.copy()
        S["h"] = tool[2] - F[2]
        S["lid0"] = lidp.copy()
        S["dish0"] = dishp.copy()
        S["lseat_tool"] = np.array([lidp[0], lidp[1], lidp[2] + 0.0045])
        # lip target: over the dish, slightly toward the flame side of centre, within 10 cm of flame
        lx = min(dishp[0] + 0.007, flame[0] + 0.088)
        ly = dishp[1] - 0.02
        S["lip_t"] = np.array([lx, ly])
        S["ps_t"] = t
        S["ls_t"] = t
        S["t_open0"] = None
        S["ret_ok"] = False
        S["pour_done"] = False
        S["lid_done"] = False

    ps = S["ps"]
    ls = S["ls"]
    flow = liq["flow_ml_s"]
    dish_ml = liq["dish_ml"]

    def pstate(n):
        S["ps"] = n
        S["ps_t"] = t

    def lstate(n):
        S["ls"] = n
        S["ls_t"] = t

    # ---------------- lid arm ----------------
    lseat = S["lseat_tool"]
    side_y = S["dish0"][1] + LID_SIDE
    lg = 0.04
    if ls == "descend":
        tgt = lseat
        S["lcmd"] = step_vec(S["lcmd"], tgt, 0.15, dt)
        lg = 0.04
        if np.linalg.norm(ltool - tgt) < 0.004 and t - S["ls_t"] > 0.8:
            lstate("grab")
        elif t - S["ls_t"] > 4.0:
            lstate("grab")
    elif ls == "grab":
        lg = S["c_lid"] - 0.004
        if t - S["ls_t"] > 0.8:
            S["loff"] = ltool - lidp
            lstate("hold")
    elif ls == "hold":
        lg = S["c_lid"] - 0.004
    elif ls == "lift":
        lg = S["c_lid"] - 0.004
        lifted = lidp[2] - S["lid0"][2]
        tgt = np.array([lseat[0], lseat[1], lseat[2] + LID_LIFT])
        if lifted >= 0.012:
            tgt[1] = side_y
        S["lcmd"] = step_vec(S["lcmd"], tgt, 0.5, dt)
        if abs(lidp[1] - side_y) < 0.01 and lifted > 0.012:
            lstate("away")
    elif ls == "away":
        lg = S["c_lid"] - 0.004
        if S["ret_ok"]:
            lstate("back")
    elif ls == "back":
        lg = S["c_lid"] - 0.004
        off = ltool - lidp
        S["loff"] = off
        seat_t = np.array([S["lid0"][0], S["lid0"][1], S["lid0"][2]]) + off
        hi = seat_t + np.array([0.0, 0.0, LID_LIFT])
        dyx = np.linalg.norm((lidp - S["lid0"])[:2])
        if dyx < 0.003:
            S["lowering"] = True
        if S.get("lowering"):
            tgt = seat_t
            S["lcmd"] = step_vec(S["lcmd"], tgt, 0.15, dt)
        else:
            tgt = np.array([seat_t[0], seat_t[1], hi[2]])
            S["lcmd"] = step_vec(S["lcmd"], tgt, 0.5, dt)
        if obs["lid_seated"] and dyx < 0.003 and (lidp[2] - S["lid0"][2]) < 0.0015:
            lstate("release")
        elif t - S["ls_t"] > 6.0 and dyx < 0.004:
            lstate("release")
    elif ls == "release":
        lg = 0.04
        if t - S["ls_t"] > 0.7:
            lstate("retreat")
    elif ls == "retreat":
        lg = 0.04
        tgt = np.array([lseat[0], lseat[1], lseat[2] + 0.12])
        S["lcmd"] = step_vec(S["lcmd"], tgt, 0.25, dt)
        if np.linalg.norm(ltool - tgt) < 0.01 or t - S["ls_t"] > 2.0:
            lstate("done")
            S["lid_done"] = True
    S["lgrip"] = lg

    # ---------------- pour arm ----------------
    pg = 0.035
    th_target = 0.0
    th_rate = 60.0
    lip_servo = True
    zt = H_HIGH
    pv = 0.25
    xy_override = None

    if ps == "approach":
        lip_servo = False
        tgt = np.array([F[0], F[1], F[2] + S["h"]])
        S["pcmd"] = step_vec(S["pcmd"], tgt, 0.12, dt)
        pg = 0.035
        if np.linalg.norm(tool - tgt) < 0.004 and t - S["ps_t"] > 0.8:
            pstate("grasp")
        elif t - S["ps_t"] > 6.0:
            pstate("grasp")
    elif ps == "grasp":
        lip_servo = False
        pg = S["c_pour"] - 0.003
        if t - S["ps_t"] > 1.0:
            S["h"] = tool[2] - F[2]
            pstate("lift")
    elif ps == "lift":
        lip_servo = False
        pg = S["c_pour"] - 0.003
        tgt = np.array([S["pcmd"][0], S["pcmd"][1], H_HIGH])
        S["pcmd"] = step_vec(S["pcmd"], tgt, 0.2, dt)
        if tool[2] > H_HIGH - 0.01 or t - S["ps_t"] > 5.0:
            pstate("carry")
    elif ps in ("carry", "pretilt", "pour", "untilt"):
        pg = S["c_pour"] - 0.003
        lip = lip_pos(F, u, th_m)
        pstar = tool[:2] + (S["lip_t"] - lip[:2])
        if ps == "carry":
            th_target = 0.0
            zt = H_HIGH
            if np.linalg.norm(pstar - tool[:2]) < 0.006 or t - S["ps_t"] > 6.0:
                if t - S["ps_t"] > 0.3:
                    pstate("pretilt")
        elif ps == "pretilt":
            th_target = TH_PRE
            th_rate = 45.0
            zt = H_HIGH
            if flow > 0.05:
                th_target = min(th_target, S["th"])
            if th_m >= TH_PRE - 4 and S["ls"] == "hold" and t - S["ps_t"] > 0.3:
                S["t_open0"] = t
                lstate("lift")
                pstate("pour")
            elif th_m >= TH_PRE - 4 and S["ls"] == "hold":
                pass
        elif ps == "pour":
            topen = t - S["t_open0"]
            lid_y_off = lidp[1] - S["dish0"][1]
            zt = H_POUR if lid_y_off >= 0.11 else H_HIGH
            if lid_y_off < 0.05:
                th_target = 85.0
                th_rate = 45.0
            else:
                th_target = TH_MAX
                if flow < 2.0:
                    th_rate = 22.0
                else:
                    th_rate = 15.0
                    r = 3.5 * (9.0 - flow)
                    if r < 0:
                        # back off
                        th_target = 0.0
                        th_rate = min(45.0, -r)
                    else:
                        th_rate = min(15.0, r)
            pred = dish_ml + 0.5 * flow
            if pred >= 22.0 or topen > 3.4 or liq["flask_ml"] < 5:
                pstate("untilt")
        elif ps == "untilt":
            th_target = 0.0
            th_rate = 110.0
            zt = H_UP
            pv = 0.5
            c = math.cos(math.radians(th_m))
            s = abs(math.sin(math.radians(th_m)))
            zb = tool[2] - 0.105 * s - 0.0325 * c
            if zb >= 0.225:
                S["ret_ok"] = True
            if abs(th_m) < 6.0 and tool[2] > H_UP - 0.03:
                pstate("return")
        # step tilt & position
        S["th"] = step_s(S["th"], th_target, th_rate, dt)
        tgt = np.array([pstar[0], pstar[1], zt])
        S["pcmd"] = step_vec(S["pcmd"], tgt, pv, dt)
    elif ps == "return":
        th_target = 0.0
        S["th"] = step_s(S["th"], 0.0, 60.0, dt)
        pg = S["c_pour"] - 0.003
        off = tool[:2] - F[:2]
        tgt = np.array([S["F0"][0] + off[0], S["F0"][1] + off[1], H_UP])
        S["pcmd"] = step_vec(S["pcmd"], tgt, 0.3, dt)
        if np.linalg.norm(tool[:2] - tgt[:2]) < 0.004:
            pstate("place")
    elif ps == "place":
        S["th"] = step_s(S["th"], 0.0, 60.0, dt)
        pg = S["c_pour"] - 0.003
        off = tool[:2] - F[:2]
        tgt = np.array([S["F0"][0] + off[0], S["F0"][1] + off[1], S["F0"][2] + S["h"] + 0.001])
        S["pcmd"] = step_vec(S["pcmd"], tgt, 0.08, dt)
        if (tool[2] - tgt[2] < 0.004 and t - S["ps_t"] > 0.5) or t - S["ps_t"] > 5.0:
            pstate("release")
    elif ps == "release":
        pg = 0.035
        S["th"] = 0.0
        if t - S["ps_t"] > 0.8:
            pstate("retreat")
            S["rt0"] = S["pcmd"].copy()
    elif ps == "retreat":
        pg = 0.035
        tgt = np.array([S["rt0"][0], S["rt0"][1] - 0.12, S["rt0"][2] + 0.0])
        S["pcmd"] = step_vec(S["pcmd"], tgt, 0.12, dt)
        if np.linalg.norm(tool - tgt) < 0.01 or t - S["ps_t"] > 2.5:
            pstate("done")
            S["pour_done"] = True
    elif ps == "done":
        pg = 0.035

    if ps in ("approach", "grasp", "lift"):
        S["th"] = 0.0

    quat = qmul(qy(-math.radians(S["th"])), S["q0"])
    quat = quat / np.linalg.norm(quat)

    if S["pour_done"] and S["lid_done"] and t > 1.0:
        return None
    if t > 56.0:
        return None

    return {
        "pour": {"pos": [float(x) for x in S["pcmd"]], "quat": [float(x) for x in quat], "grip": float(pg)},
        "lid": {"pos": [float(x) for x in S["lcmd"]], "quat": [float(x) for x in S["lq"]], "grip": float(S["lgrip"])},
    }
