"""Pour one agar plate with two Panda arms.

Sequence: both hands go to their grasps (flask neck, lid rim); the flask is lifted, carried next
to the dish and tipped to just below the angle at which agar starts to run; the lid is lifted and
slid aside; the flask lip moves over the dish centre, the tilt is driven in closed loop on the
poured volume, the flask tips back and backs off, the lid comes back and is released on its seat;
the flask is put back where it stood and released.
"""

import math
import numpy as np

S = {}
LOG = False
DEG = math.pi / 180.0

# flask geometry (overwritten from info in reset)
FLASK_H = 0.180
RIM_R = 0.017
BASE_R = 0.0525

# liquid model identified from a development episode:
#   agar starts to run when the flask tilt passes thr(V); flow = FLOW_C * (tilt - thr)^FLOW_N
THR_A = 88.64      # deg at V = 153.7 mL
THR_B = 0.057      # deg per mL poured
THR_V = 153.7
FLOW_C = 1.70
FLOW_N = 1.865

TARGET_ML = 22.0
F_MAX = 20.0       # mL/s
F_DECEL = 40.0     # mL/s^2
PRE_MARGIN = 2.5 * DEG

LEAD = 5.5         # control steps of lead to cancel the tracking lag of the arms
LID_LIFT = 0.024
LID_SIDE = 0.15
LAMP_R = 0.030     # the lamp's glass; the dish stands so close to it that the lid can brush it
LAMP_GAP = 0.0006  # keep the lid at least this far from the glass
LID_PLAY = 0.0013  # the lid may sit this far off-centre on the base (measured play is about 1.5 mm)
LID_AWAY = 0.0010  # extra distance from the lamp while the lid is carried
PRE_DX = 0.07      # lip waits this far beyond the dish centre (+X)
POUR_DX = 0.0
H_POUR = 0.15      # height of the grip point while pouring


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qaxis(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])


def qrot(q, v):
    w = q[0]
    u = np.array(q[1:], float)
    v = np.asarray(v, float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def thr_of(v_ml):
    """Flask tilt (rad) at which agar starts to run when the flask holds v_ml."""
    return (THR_A + THR_B * (THR_V - v_ml)) * DEG


def lead(des, prev, tgt, step):
    """Command that runs ahead of `des` to cancel the arm's lag, never beyond the move's end `tgt`."""
    des = np.asarray(des, float)
    c = des + LEAD * np.clip(des - np.asarray(prev, float), -step, step)
    tgt = np.asarray(tgt, float)
    return np.clip(c, np.minimum(des, tgt), np.maximum(des, tgt))


def reset(info):
    global FLASK_H, RIM_R, BASE_R
    S.clear()
    S["info"] = info
    try:
        fl = info["labware"]["flask"]
        FLASK_H = float(fl["height_m"])
        RIM_R = float(fl["neck_outer_radius_m"])
        BASE_R = float(fl["base_radius_m"])
    except Exception:
        pass


def hgrip(th):
    """Height of the grip point that keeps the flask's foot clear of the bench at tilt th."""
    return max(H_POUR, (FLASK_H - S["a"]) * math.cos(th) + BASE_R * math.sin(th) + 0.035)


def G_of(lipx, lipy, th):
    """Grip point that puts the pouring lip at (lipx, lipy) when the flask is tilted th towards -X."""
    a = S["a"]
    return np.array([lipx + a * math.sin(th) + RIM_R * math.cos(th), lipy, hgrip(th)])


def go(name, t):
    S["state"] = name
    S["t0"] = t
    S["P_s"] = S["P_des"].copy()
    S["L_s"] = S["L_des"].copy()
    S["th_s"] = S["th_des"]
    S["lipx_s"] = S.get("lipx", 0.0)
    S["sub"] = 0
    S["tsub"] = t
    if LOG:
        print("STATE", round(t, 3), name)


def init(obs):
    a = obs["arms"]
    o = obs["objects"]
    info = S["info"]
    S["Pq0"] = np.array(a["pour"]["tool_quat"], float)
    S["Lq0"] = np.array(a["lid"]["tool_quat"], float)
    S["P_des"] = np.array(a["pour"]["tool_pos"], float)
    S["L_des"] = np.array(a["lid"]["tool_pos"], float)
    S["P_tgt"] = S["P_des"].copy()
    S["L_tgt"] = S["L_des"].copy()
    S["P_prev"] = S["P_des"].copy()
    S["L_prev"] = S["L_des"].copy()
    S["P_start"] = S["P_des"].copy()
    S["L_start"] = S["L_des"].copy()
    S["th_des"] = 0.0
    S["th_tgt"] = 0.0
    S["th_prev"] = 0.0
    S["bias"] = 0.0
    S["P_grip"] = 0.04
    S["L_grip"] = 0.04
    ax = qrot(S["Pq0"], [0, 0, 1])
    S["axis"] = ax / np.linalg.norm(ax)
    S["flask0"] = np.array(o["flask"]["pos"], float)
    S["dish0"] = np.array(o["dish_base"]["pos"], float)
    S["lid0"] = np.array(o["dish_lid"]["pos"], float)
    S["V0"] = float(obs["liquid"]["flask_ml"])
    S["cP"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["cL"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["lid_h"] = float(info["labware"]["dish"]["lid_height_m"])
    S["a"] = 0.018
    S["dt"] = float(info.get("control_dt_s", 0.02))
    S["lid_off"] = np.zeros(2)
    S["lid_offz"] = -(0.6 * S["lid_h"] + 0.0008)
    S["th_pre"] = thr_of(S["V0"]) - PRE_MARGIN
    # grasp poses
    zg = S["P_des"][2]
    if not (S["flask0"][2] + 0.150 <= zg <= S["flask0"][2] + 0.174):
        zg = S["flask0"][2] + 0.162
    S["P_grasp"] = np.array([S["flask0"][0], S["flask0"][1], zg])
    S["L_down"] = np.array([S["lid0"][0], S["lid0"][1], S["lid0"][2] + 0.6 * S["lid_h"] + 0.0005])
    # the lamp: where the lid has to sit on the base so that it stays clear of the glass
    lamp = np.array(o["flame"], float)[:2]
    try:
        lid_r = float(info["labware"]["dish"]["lid_outer_radius_m"])
    except Exception:
        lid_r = 0.04575
    v = S["dish0"][:2] - lamp
    dist = float(np.linalg.norm(v))
    u = v / dist if dist > 1e-6 else np.array([1.0, 0.0])
    need = float(np.clip(LAMP_R + lid_r + LAMP_GAP - dist, 0.0, LID_PLAY))
    off0 = S["lid0"][:2] - S["dish0"][:2]
    nudge = max(0.0, need - float(np.dot(off0, u)))
    S["u3"] = np.array([u[0], u[1], 0.0])
    S["nudge"] = nudge
    S["off_tgt"] = off0 + u * nudge
    S["L_nudged"] = S["L_down"] + S["u3"] * nudge
    if LOG:
        print("LAMP dist_mm %.2f need_mm %.2f off0_mm %.2f %.2f nudge_mm %.2f" % (dist * 1000, need * 1000, off0[0] * 1000, off0[1] * 1000, nudge * 1000))
    # if the agar starts hotter than the pouring window, wait for it to cool
    S["t_wait"] = 0.0
    try:
        T0 = float(info["labware"]["flask"]["agar_c_at_start"])
        hi = float(info["numbers"]["pour_temperature_c"][1])
        if LOG:
            print("TEMP0", T0, "V0", S["V0"])
        if T0 > hi - 0.15:
            S["t_wait"] = min(40.0, (T0 - (hi - 0.15)) / 0.013)
    except Exception:
        pass
    S["init"] = True
    go("approach", float(obs["t"]))


def flask_tilt(obs):
    up = obs["objects"]["flask"]["up"]
    return math.atan2(-float(up[0]), float(up[2]))


def lip_of(obs):
    o = obs["objects"]["flask"]
    up = np.array(o["up"], float)
    p = np.array(o["pos"], float)
    n = np.array([0.0, 0.0, -1.0]) + up[2] * up
    nn = np.linalg.norm(n)
    n = n / nn if nn > 1e-6 else np.array([-1.0, 0.0, 0.0])
    return p + FLASK_H * up + RIM_R * n


def act(obs):
    t = float(obs["t"])
    if "init" not in S:
        init(obs)
    dt = S["dt"]
    st = S["state"]
    tau = t - S["t0"]
    o = obs["objects"]
    liq = obs["liquid"]
    flow = float(liq["flow_ml_s"])
    V = float(liq["flask_ml"])
    poured = S["V0"] - V
    fpos = np.array(o["flask"]["pos"], float)
    ftilt = flask_tilt(obs)
    lip = lip_of(obs)
    lidp = np.array(o["dish_lid"]["pos"], float)
    basep = np.array(o["dish_base"]["pos"], float)
    Ptool = np.array(obs["arms"]["pour"]["tool_pos"], float)
    Ltool = np.array(obs["arms"]["lid"]["tool_pos"], float)
    done = False
    pouring = False

    lipy = S["dish0"][1]
    lipx_pre = S["dish0"][0] + PRE_DX
    lipx_pour = S["dish0"][0] + POUR_DX

    if st == "approach":
        S["P_tgt"] = S["P_grasp"]
        S["P_des"] = S["P_start"] + (S["P_grasp"] - S["P_start"]) * smooth(tau / 1.3)
        S["L_tgt"] = S["L_down"]
        S["L_des"] = S["L_start"] + (S["L_down"] - S["L_start"]) * smooth(tau / 1.2)
        err = max(np.linalg.norm(Ptool - S["P_grasp"]), np.linalg.norm(Ltool - S["L_down"]))
        if (tau >= 1.4 and err < 0.0005) or tau >= 2.6:
            go("grasp", t)
    elif st == "grasp":
        S["P_grip"] = S["cP"] - 0.006
        S["L_grip"] = S["cL"] - 0.004
        if tau >= 0.5:
            go("lift", t)
    elif st == "lift":
        S["P_tgt"] = S["P_s"] + np.array([0, 0, 0.06])
        S["P_des"] = S["P_s"] + np.array([0, 0, 0.06]) * smooth(tau / 0.8)
        S["L_tgt"] = S["L_nudged"]      # slide the seated lid away from the lamp if it is too close
        S["L_des"] = S["L_down"] + (S["L_nudged"] - S["L_down"]) * smooth(tau / 0.7)
        if tau >= 1.0:
            up = np.array(o["flask"]["up"], float)
            ag = float(np.dot(Ptool - fpos, up))
            if 0.150 < ag < 0.176:
                S["a"] = FLASK_H - ag
            S["flask_offz"] = float(Ptool[2] - fpos[2])
            S["P_lifted"] = S["P_tgt"].copy()
            go("prepour", t)
    elif st == "prepour":
        if flow > 0.02:   # should never happen: back the tilt off
            S["th_pre"] = min(S["th_pre"], ftilt - 3 * DEG)
        s = smooth(tau / 2.2)
        Gp = G_of(lipx_pre, lipy, S["th_pre"])
        S["P_tgt"] = Gp
        S["P_des"] = S["P_s"] + (Gp - S["P_s"]) * s
        S["th_tgt"] = S["th_pre"]
        S["th_des"] = S["th_pre"] * s
        S["lipx"] = lipx_pre
        if tau >= 2.4:
            go("hold", t)
    elif st == "hold":
        # trim the wrist so that the flask itself (not the hand) sits at the waiting tilt
        if flow > 0.02:
            S["th_pre"] -= 1.0 * DEG
        S["th_des"] = S["th_tgt"] = S["th_pre"]
        S["P_des"] = S["P_tgt"] = G_of(S["lipx"], lipy, S["th_des"])
        S["bias"] = float(np.clip(S["bias"] + 0.08 * (S["th_pre"] - ftilt), -3 * DEG, 3 * DEG))
        ready = abs(S["th_pre"] - ftilt) < 0.15 * DEG and abs(lip[0] - lipx_pre) < 0.003
        if t >= S["t_wait"] and ((tau >= 0.7 and ready) or tau >= 2.5):
            S["lid_off"] = lidp[:2] - Ltool[:2]
            go("open", t)
    elif st == "open":
        # lid up and aside; the flask comes in behind it; then pour
        z = LID_LIFT * smooth(tau / 0.16)
        y = LID_SIDE * smooth((tau - 0.08) / 0.5)
        away = LID_AWAY * smooth((tau - 0.08) / 0.2)
        S["L_des"] = S["L_nudged"] + np.array([0, y, z]) + S["u3"] * away
        S["L_tgt"] = S["L_nudged"] + np.array([0, LID_SIDE, LID_LIFT]) + S["u3"] * LID_AWAY
        lid_dy = Ltool[1] - S["L_down"][1]
        if S["sub"] == 0 and lid_dy >= 0.11:
            S["sub"] = 1
            S["tsub"] = t
        if S["sub"] >= 1:
            S["lipx"] = lipx_pre + (lipx_pour - lipx_pre) * smooth((t - S["tsub"]) / 0.35)
        if S["sub"] == 1 and lip[0] <= lipx_pour + 0.012 and lid_dy >= 0.13:
            S["sub"] = 2
            if LOG:
                print("POURSTART", t)
        if S["sub"] == 2:
            rem = TARGET_ML - poured
            if rem <= 0.4:
                if LOG:
                    print("POUREND", t, poured)
                go("close", t)
                st = "close"
                tau = 0.0
            else:
                pouring = True
                f_des = min(F_MAX, math.sqrt(2.0 * F_DECEL * rem))
                d_des = (f_des / FLOW_C) ** (1.0 / FLOW_N) * DEG
                S["th_des"] = min(thr_of(V) + d_des, S["th_des"] + 40 * DEG * dt)
        if st == "open":
            S["P_des"] = G_of(S["lipx"], lipy, S["th_des"])
            S["P_tgt"] = G_of(lipx_pour, lipy, S["th_des"]) if S["sub"] >= 1 else S["P_des"]
            if tau > 6.0:   # something went wrong: do not leave the dish open
                go("close", t)
                st = "close"
                tau = 0.0
    if st == "close":
        # tip back; once the stream has stopped back off; the lid returns behind the flask
        S["th_des"] = S["th_tgt"] = thr_of(V) - 4.0 * DEG
        if S["sub"] == 0 and (flow < 0.05 or tau > 0.6):
            S["sub"] = 1
            S["tsub"] = t
            S["lid_off"] = lidp[:2] - Ltool[:2]
            S["lid_offz"] = float(lidp[2] - Ltool[2])
        if S["sub"] >= 1:
            S["lipx"] = S["lipx_s"] + (lipx_pre - S["lipx_s"]) * smooth((t - S["tsub"]) / 0.35)
        S["P_des"] = G_of(S["lipx"], lipy, S["th_des"])
        S["P_tgt"] = G_of(lipx_pre, lipy, S["th_des"]) if S["sub"] >= 1 else S["P_des"]
        if S["sub"] == 1 and lip[0] >= S["dish0"][0] + 0.03:
            S["sub"] = 2
            S["tlid"] = t
            S["L_s"] = S["L_des"].copy()
        if S["sub"] >= 2:
            s = smooth((t - S["tlid"]) / 0.5)
            if s >= 1.0:   # keep measuring where the lid sits in the hand
                S["lid_off"] = 0.85 * S["lid_off"] + 0.15 * (lidp[:2] - Ltool[:2])
            tgt_xy = basep[:2] + S["off_tgt"] - S["lid_off"]
            xy = S["L_s"][:2] + (tgt_xy - S["L_s"][:2]) * s
            z = S["L_s"][2]
            z_end = max(S["L_down"][2], S["lid0"][2] + 0.0004 - S["lid_offz"])
            exy = float(np.linalg.norm(lidp[:2] - basep[:2] - S["off_tgt"]))
            if S["sub"] == 2 and s >= 1.0 and (exy < 0.0005 or t - S["tlid"] > 1.5):
                S["sub"] = 3
                S["tdesc"] = t
            if S["sub"] >= 3:
                z = S["L_s"][2] + (z_end - S["L_s"][2]) * smooth((t - S["tdesc"]) / 0.32)
                S["L_tgt"] = np.array([tgt_xy[0], tgt_xy[1], z_end])
                pushed = (lidp[2] - Ltool[2]) - S["lid_offz"] > 0.0007
                if lidp[2] <= S["lid0"][2] + 0.0012 or pushed or t - S["tdesc"] > 0.8:
                    zz = max(z, Ltool[2]) if pushed else z
                    S["L_des"] = np.array([xy[0], xy[1], zz])
                    S["L_tgt"] = np.array([xy[0], xy[1], max(zz, z_end)])
                    go("lid_release", t)
                    st = "lid_release"
            else:
                S["L_tgt"] = np.array([tgt_xy[0], tgt_xy[1], z])
            if st == "close":
                S["L_des"] = np.array([xy[0], xy[1], z])
    elif st == "lid_release":
        S["L_grip"] = 0.04
        if tau >= 0.4:
            go("return", t)
    elif st == "return":
        # lid hand up and away; flask upright and back above its place
        S["L_tgt"] = S["L_s"] + np.array([0, 0, 0.10])
        S["L_des"] = S["L_s"] + np.array([0, 0, 0.10]) * smooth(tau / 1.0)
        s = smooth(tau / 2.2)
        S["P_tgt"] = S["P_lifted"]
        S["P_des"] = S["P_s"] + (S["P_lifted"] - S["P_s"]) * s
        S["th_tgt"] = 0.0
        S["th_des"] = S["th_s"] * (1.0 - s)
        S["bias"] *= 0.97
        if tau >= 2.5:
            S["bias"] = 0.0
            go("lower", t)
    elif st == "lower":
        z_end = S["flask0"][2] + 0.0012 + S["flask_offz"]
        z_end = max(z_end, S["P_grasp"][2] - 0.002)
        tgt = np.array([S["P_s"][0], S["P_s"][1], z_end])
        S["P_tgt"] = tgt
        S["P_des"] = S["P_s"] + (tgt - S["P_s"]) * smooth(tau / 1.2)
        if tau >= 1.7:
            go("release", t)
    elif st == "release":
        S["P_grip"] = 0.04
        if tau >= 0.5:
            go("retreat", t)
    elif st == "retreat":
        S["P_tgt"] = S["P_s"] + np.array([0, -0.10, 0])
        S["P_des"] = S["P_s"] + np.array([0, -0.10, 0]) * smooth(tau / 1.0)
        if tau >= 1.2:
            go("done", t)
    elif st == "done":
        done = True

    # lead compensation: the arms follow a command with a lag of about 0.11 s
    P_cmd = lead(S["P_des"], S["P_prev"], S["P_tgt"], 0.01)
    L_cmd = lead(S["L_des"], S["L_prev"], S["L_tgt"], 0.01)
    if pouring:
        th_cmd = S["th_des"] + LEAD * float(np.clip(S["th_des"] - S["th_prev"], -1.0 * DEG, 1.0 * DEG))
    else:
        th_cmd = float(lead([S["th_des"]], [S["th_prev"]], [S["th_tgt"]], 1.0 * DEG)[0])
    th_cmd += S["bias"]
    S["P_prev"] = np.array(S["P_des"], float).copy()
    S["L_prev"] = np.array(S["L_des"], float).copy()
    S["th_prev"] = S["th_des"]

    qP = qmul(qaxis(S["axis"], -th_cmd), S["Pq0"])
    if LOG:
        row = [t, S["th_des"] / DEG, ftilt / DEG, th_cmd / DEG] + list(S["P_des"]) + Ptool.tolist() \
            + [float(obs["arms"]["pour"]["opening"]), float(obs["arms"]["pour"]["q"][6])] \
            + list(S["L_des"]) + Ltool.tolist() + [float(obs["arms"]["lid"]["opening"])] \
            + fpos.tolist() + list(map(float, o["flask"]["up"])) + lidp.tolist() + list(map(float, o["dish_lid"]["up"])) \
            + basep.tolist() + [1.0 if obs["lid_seated"] else 0.0] \
            + [float(liq["dish_ml"]), V, float(liq["spilled_ml"]), flow]
        print("LOG", S["state"], " ".join("%.5f" % v for v in row))
    if done:
        return None
    return {"pour": {"pos": P_cmd.tolist(), "quat": qP.tolist(), "grip": float(S["P_grip"])},
            "lid": {"pos": L_cmd.tolist(), "quat": S["Lq0"].tolist(), "grip": float(S["L_grip"])}}
