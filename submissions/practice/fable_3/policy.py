"""Pour one agar plate with two Panda arms.

pour arm: grasp the flask by its neck, lift, tilt it (wrist roll, mouth towards -X) to just below the
          pouring angle away from the dish, slide in over the dish once the lid is out of the way, pour
          under flow feedback, tilt back, slide out, put the flask back where it stood.
lid arm : grasp the lid on the dish, lift it 3.5 cm and carry it 16 cm towards +Y while the flask
          pours, bring it straight back and seat it, let go.
"""

import math
import numpy as np

VERBOSE = False    # True: one LOG line per control step

S = {}

# labware (overwritten from info in reset when available)
FLASK_H = 0.180
NECK_R = 0.017

# flow model identified on a slow tilt sweep:
#   flow [mL/s] = K * (tilt - tilt_thr(V))**P,   tilt_thr(V) = TH0 + B * (V_REF - V)
K_FLOW = 3289.0
P_FLOW = 1.85
B_THR = 0.0010
TH0 = 1.548
V_REF = 153.715

Z_POUR = 0.115       # height of the pouring lip above the bench while pouring
PRE_MARGIN = 0.04    # staged tilt is this far below the pouring threshold
F_TARGET = 15.0      # mL/s while pouring
TARGET_ML = 22.8     # agar to put in the dish
TAIL_S = 0.030       # flow keeps going for about this long after the tilt-back command
KI = 0.008           # rad/s per mL/s of flow error
X_STAGE = 0.085      # lip this far beyond the dish centre (+X) while waiting for the lid
X_POUR = 0.010       # lip this far beyond the dish centre (+X) while pouring
Y_POUR = -0.010      # and this far in Y (away from the lid hand)
LID_DY = 0.16
LID_DZ = 0.035
T_MOVE_IN = 0.45     # after the lid starts to lift
LID_RETURN_DELAY = 0.10


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qrot(q, v):
    qv = np.array([0.0, v[0], v[1], v[2]])
    return qmul(qmul(q, qv), qconj(q))[1:]


def qaxis(axis, ang):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def glide(a, b, t, T):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a + (b - a) * smooth(t / T)


def vec(x):
    if isinstance(x, dict):
        x = x["pos"]
    return np.array(x, dtype=float)


def say(*a):
    print(*a)


def reset(info):
    global FLASK_H, NECK_R
    S.clear()
    S["lid_contact"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["pour_contact"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    try:
        FLASK_H = float(info["labware"]["flask"]["height_m"])
        NECK_R = float(info["labware"]["flask"]["neck_outer_radius_m"])
    except Exception:
        pass


def zlip(th):
    """Lip height that keeps the flask's foot and the hand clear of the bench at tilt th."""
    return max(Z_POUR, 0.025 + 0.0355 * math.sin(th) + 0.18 * math.cos(th))


def thr(v):
    """Tilt (rad) at which a flask holding v mL starts to pour."""
    return TH0 + B_THR * (V_REF - v)


def pour_pose(L, th):
    """Tool pose that puts the pouring lip at L with the flask tilted th towards -X."""
    q = qmul(qaxis([0, 1, 0], -th), S["pq0"])
    pos = np.asarray(L, dtype=float) - qrot(q, S["lip_tool"])
    return pos, q


def pset(state, t):
    S["pstate"] = state
    S["pt0"] = t
    say(f"PSTATE {state} t={t:.2f}")


def lset(state, t):
    S["lstate"] = state
    S["lt0"] = t
    say(f"LSTATE {state} t={t:.2f}")


def act(obs):
    t = float(obs["t"])
    dt = 0.02
    O = obs["objects"]
    A = obs["arms"]
    liq = obs["liquid"]
    flask_p = vec(O["flask"]["pos"])
    flask_up = vec(O["flask"]["up"])
    dish_p = vec(O["dish_base"]["pos"])
    lid_p = vec(O["dish_lid"]["pos"])
    p_tool = vec(A["pour"]["tool_pos"])
    p_quat = vec(A["pour"]["tool_quat"])
    l_tool = vec(A["lid"]["tool_pos"])
    l_quat = vec(A["lid"]["tool_quat"])
    flow = float(liq["flow_ml_s"])
    flask_ml = float(liq["flask_ml"])
    th_act = math.atan2(-flask_up[0], flask_up[2])
    seated = bool(obs["lid_seated"])

    if "init" not in S:
        S["init"] = True
        S["pq0"] = p_quat.copy()
        S["pp0"] = p_tool.copy()
        S["lq0"] = l_quat.copy()
        S["lp0"] = l_tool.copy()
        S["dish0"] = dish_p.copy()
        S["V0"] = flask_ml
        S["grasp"] = np.array([flask_p[0], flask_p[1], p_tool[2]])
        S["lid_down"] = np.array([lid_p[0], lid_p[1], lid_p[2] + 0.6 * S["skirt"]])
        S["th"] = 0.0
        S["off"] = 0.003
        S["th_pre"] = thr(flask_ml) - PRE_MARGIN
        S["T_open"] = None
        S["T_flow_done"] = None
        S["I"] = 0.0
        S["pcmd"] = (p_tool.copy(), p_quat.copy(), 0.035)
        S["lcmd"] = (l_tool.copy(), l_quat.copy(), 0.04)
        say(f"INIT V0={flask_ml:.2f} th_pre={S['th_pre']:.4f} dish={dish_p} flask={flask_p} lid={lid_p}")
        pset("approach", t)
        lset("descend", t)

    lost = S["V0"] - flask_ml
    XS = S["dish0"][0] + X_STAGE
    XP = S["dish0"][0] + X_POUR
    YP = S["dish0"][1] + Y_POUR

    # ---------------- pour arm ----------------
    ps = S["pstate"]
    pt = t - S["pt0"]
    gclosed = S["pour_contact"] - 0.004

    # never let agar out while the flask is not over the dish
    if ps in ("tilt_up", "to_stage", "staged", "move_in") and flow > 0.0:
        S["th_pre"] -= 0.02
        say(f"GUARD flow before pour, th_pre -> {S['th_pre']:.4f} t={t:.2f}")

    if ps == "approach":
        S["pcmd"] = (glide(S["pp0"], S["grasp"], pt, 1.0), S["pq0"], 0.035)
        if pt >= 1.2:
            pset("close", t)
    elif ps == "close":
        S["pcmd"] = (S["grasp"], S["pq0"], gclosed)
        if pt >= 0.6:
            lip_world = flask_p + FLASK_H * flask_up + NECK_R * np.array([-1.0, 0.0, 0.0])
            S["lip_tool"] = qrot(qconj(p_quat), lip_world - p_tool)
            S["L0"] = lip_world.copy()
            pset("lift", t)
    elif ps == "lift":
        L = glide(S["L0"], [S["L0"][0], S["L0"][1], zlip(0.0)], pt, 0.8)
        p, q = pour_pose(L, 0.0)
        S["pcmd"] = (p, q, gclosed)
        if pt >= 0.9:
            pset("tilt_up", t)
    elif ps == "tilt_up":
        s = smooth(pt / 3.0)
        th = S["th_pre"] * s
        S["th"] = th
        L = np.array([S["L0"][0], S["L0"][1] + (YP - S["L0"][1]) * s, zlip(th)])
        p, q = pour_pose(L, th)
        S["pcmd"] = (p, q, gclosed)
        if pt >= 3.1:
            pset("to_stage", t)
    elif ps == "to_stage":
        s = smooth(pt / 0.8)
        S["th"] = S["th_pre"]
        L = np.array([S["L0"][0] + (XS - S["L0"][0]) * s, YP, zlip(S["th"])])
        p, q = pour_pose(L, S["th"])
        S["pcmd"] = (p, q, gclosed)
        if pt >= 1.2:
            S["off"] = min(0.01, max(-0.01, S["th"] - th_act))
            say(f"STAGED off={S['off']:.4f} th_cmd={S['th']:.4f} th_act={th_act:.4f}")
            pset("staged", t)
    elif ps == "staged":
        S["th"] = S["th_pre"]
        p, q = pour_pose([XS, YP, zlip(S["th"])], S["th"])
        S["pcmd"] = (p, q, gclosed)
        if S["T_open"] is None and S["lstate"] == "ready":
            S["T_open"] = t
            say(f"OPEN t={t:.2f}")
        if S["T_open"] is not None and t - S["T_open"] >= T_MOVE_IN:
            pset("move_in", t)
    elif ps == "move_in":
        s = smooth(pt / 0.55)
        S["th"] = S["th_pre"]
        L = np.array([XS + (XP - XS) * s, YP, zlip(S["th"])])
        p, q = pour_pose(L, S["th"])
        S["pcmd"] = (p, q, gclosed)
        if pt >= 0.6:
            S["I"] = 0.0
            pset("pour", t)
    elif ps == "pour":
        delta = (F_TARGET / K_FLOW) ** (1.0 / P_FLOW)
        if pt > 0.25:
            S["I"] = min(0.03, max(-0.03, S["I"] + KI * (F_TARGET - flow) * dt))
        S["th"] = thr(flask_ml) + delta + S["I"] + S["off"]
        p, q = pour_pose([XP, YP, zlip(S["th"])], S["th"])
        S["pcmd"] = (p, q, gclosed)
        if lost + TAIL_S * flow >= TARGET_ML or pt > 2.8:
            say(f"CUT t={t:.2f} lost={lost:.2f} flow={flow:.2f} pt={pt:.2f}")
            S["th"] = S["th_pre"]
            p, q = pour_pose([XP, YP, zlip(S["th"])], S["th"])
            S["pcmd"] = (p, q, gclosed)
            pset("back", t)
    elif ps == "back":
        S["th"] = S["th_pre"]
        p, q = pour_pose([XP, YP, zlip(S["th"])], S["th"])
        S["pcmd"] = (p, q, gclosed)
        if flow <= 0.0 and pt >= 0.06:
            S["T_flow_done"] = t
            say(f"FLOWDONE t={t:.2f} lost={lost:.2f}")
            pset("retreat", t)
    elif ps == "retreat":
        s = smooth(pt / 0.45)
        L = np.array([XP + (XS - XP) * s, YP, zlip(S["th"])])
        p, q = pour_pose(L, S["th"])
        S["pcmd"] = (p, q, gclosed)
        if pt >= 0.6:
            pset("out", t)
    elif ps == "out":
        s = smooth(pt / 0.7)
        L = np.array([XS + (S["L0"][0] - XS) * s, YP, zlip(S["th"])])
        p, q = pour_pose(L, S["th"])
        S["pcmd"] = (p, q, gclosed)
        if pt >= 0.8:
            pset("untilt", t)
    elif ps == "untilt":
        s = smooth(pt / 2.5)
        th = S["th_pre"] * (1.0 - s)
        S["th"] = th
        L = np.array([S["L0"][0], YP + (S["L0"][1] - YP) * s, zlip(th)])
        p, q = pour_pose(L, th)
        S["pcmd"] = (p, q, gclosed)
        if pt >= 2.7:
            pset("lower", t)
    elif ps == "lower":
        L = glide([S["L0"][0], S["L0"][1], zlip(0.0)], S["L0"] + np.array([0, 0, 0.001]), pt, 1.0)
        p, q = pour_pose(L, 0.0)
        S["pcmd"] = (p, q, gclosed)
        if pt >= 1.4:
            S["rel_pos"] = S["pcmd"][0]
            pset("release", t)
    elif ps == "release":
        S["pcmd"] = (S["rel_pos"], S["pq0"], 0.035)
        if pt >= 0.6:
            pset("retract", t)
    elif ps == "retract":
        S["pcmd"] = (glide(S["rel_pos"], S["pp0"], pt, 1.0), S["pq0"], 0.035)
        if pt >= 1.2:
            pset("done", t)

    # ---------------- lid arm ----------------
    ls = S["lstate"]
    lt = t - S["lt0"]
    lclosed = S["lid_contact"] - 0.004
    dn = S["lid_down"]
    if ls == "descend":
        S["lcmd"] = (glide(S["lp0"], dn, lt, 1.2), S["lq0"], 0.04)
        if lt >= 1.4:
            lset("close", t)
    elif ls == "close":
        S["lcmd"] = (dn, S["lq0"], lclosed)
        if lt >= 0.6:
            lset("ready", t)
    elif ls == "ready":
        if S["T_open"] is not None:
            lset("lift", t)
            ls, lt = "lift", 0.0
    if ls == "lift":
        z = dn[2] + LID_DZ * smooth(lt / 0.35)
        y = dn[1] + LID_DY * smooth((lt - 0.25) / 0.6)
        S["lcmd"] = (np.array([dn[0], y, z]), S["lq0"], lclosed)
        if lt >= 0.9:
            lset("hold", t)
    elif ls == "hold":
        if S["T_flow_done"] is not None and t - S["T_flow_done"] >= LID_RETURN_DELAY:
            lset("return", t)
            ls, lt = "return", 0.0
    if ls == "return":
        y = dn[1] + LID_DY * (1.0 - smooth(lt / 0.6))
        z = dn[2] + LID_DZ * (1.0 - smooth((lt - 0.5) / 0.35))
        S["lcmd"] = (np.array([dn[0], y, z]), S["lq0"], lclosed)
        if lt >= 1.3:
            lset("lrelease", t)
    elif ls == "lrelease":
        S["lcmd"] = (dn, S["lq0"], 0.04)
        if lt >= 0.5:
            lset("raise", t)
    elif ls == "raise":
        S["lcmd"] = (glide(dn, S["lp0"], lt, 0.8), S["lq0"], 0.04)
        if lt >= 1.0:
            lset("done", t)

    pc, pq, pg = S["pcmd"]
    lc, lq, lg = S["lcmd"]

    if VERBOSE:
        perr = np.linalg.norm(p_tool - pc)
        lerr = np.linalg.norm(l_tool - lc)
        lipx = flask_p + FLASK_H * flask_up
        print(f"LOG t={t:.2f} ps={S['pstate']} ls={S['lstate']} th={S['th']:.4f} tha={th_act:.4f} "
              f"flow={flow:.3f} fl={flask_ml:.3f} dish={float(liq['dish_ml']):.3f} sp={float(liq['spilled_ml']):.3f} "
              f"perr={perr * 1000:.1f} lerr={lerr * 1000:.1f} seated={seated} "
              f"lid=({lid_p[0]:.4f},{lid_p[1]:.4f},{lid_p[2]:.4f}) "
              f"top=({lipx[0]:.4f},{lipx[1]:.4f},{lipx[2]:.4f}) I={S['I']:.4f}")

    if S["pstate"] == "done" and S["lstate"] == "done":
        return None
    return {"pour": {"pos": [float(v) for v in pc], "quat": [float(v) for v in pq], "grip": float(pg)},
            "lid": {"pos": [float(v) for v in lc], "quat": [float(v) for v in lq], "grip": float(lg)}}
