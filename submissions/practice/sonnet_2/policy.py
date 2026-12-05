import math
import numpy as np

S = {}
NECK = 0.162      # tool height above flask foot
TOP = 0.018       # rim above tool point
RIM = 0.017
LIPZ = 0.12
TARGET = 22.0
DEBUG = True
PRE = math.radians(70)
FLOW = 18.0
KP = 1.5
LAG = 0.06


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qaxis(axis, ang):
    s = math.sin(ang / 2)
    return np.array([math.cos(ang / 2), axis[0]*s, axis[1]*s, axis[2]*s])


def lip_rel(phi):
    """rim lowest point relative to tool point for tilt phi (rad), top toward -X."""
    a = np.array([-math.sin(phi), 0, math.cos(phi)])
    n = np.array([-math.cos(phi), 0, -math.sin(phi)])
    return TOP * a + RIM * n


def step_to(cur, goal, vmax, dt=0.02):
    d = goal - cur
    n = np.linalg.norm(d)
    if n <= vmax * dt:
        return np.array(goal, float)
    return cur + d / n * vmax * dt


def reset(info):
    S.clear()
    S["contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["ph"] = "init"


def act(obs):
    t = obs["t"]
    dt = 0.02
    ob = obs["objects"]
    dish = np.array(ob["dish_base"]["pos"])
    lidp = np.array(ob["dish_lid"]["pos"])
    flask = np.array(ob["flask"]["pos"])
    liq = obs["liquid"]
    pt = np.array(obs["arms"]["pour"]["tool_pos"])
    lt = np.array(obs["arms"]["lid"]["tool_pos"])
    if "init" == S["ph"]:
        S["ph"] = "go"
        S["pq0"] = np.array(obs["arms"]["pour"]["tool_quat"])
        S["lq0"] = np.array(obs["arms"]["lid"]["tool_quat"])
        S["lq90"] = qmul(qaxis([0, 0, 1], math.pi / 2), S["lq0"])
        S["pcmd"] = pt.copy()
        S["lcmd"] = lt.copy()
        S["lq"] = S["lq0"].copy()
        S["pgrip"] = 0.035
        S["lgrip"] = 0.04
        S["phi"] = 0.0
        S["lid_home"] = lidp.copy()
        S["grasp_z"] = lidp[2] + 0.6 * S["skirt"]
        S["lgrasp"] = np.array([lidp[0], lidp[1], S["grasp_z"]])
        S["lid_off"] = lidp[:2] - dish[:2]
        S["fgrasp"] = np.array([flask[0], flask[1], flask[2] + NECK])
        S["lstage"] = 0
        S["fy_off"] = S["fgrasp"][1] - flask[1]
        S["pstage"] = 0
        S["tmark"] = 0.0
        S["lang"] = 0.0
    P = S["ph"]
    # ---------- lid arm ----------
    ls = S["lstage"]
    lgoal = S["lcmd"]
    lv = 0.15
    if ls == 0:   # rotate hand 90 deg about z while staying above, then descend
        k = 1
        lgoal = S["lgrasp"]
        if np.linalg.norm(lt - S["lgrasp"]) < 0.004:
            S["lstage"] = 1
            S["ltm"] = t
    elif ls == 1:  # grasp
        S["lgrip"] = S["contact"] - 0.004
        lgoal = S["lgrasp"]
        if t - S["ltm"] > 0.7:
            S["lstage"] = 2
    elif ls == 2:  # wait for pour arm ready
        lgoal = S["lgrasp"]
        if S["pstage"] >= 3:
            S["lstage"] = 3
    elif ls == 3:  # lift then slide +y
        up = S["lgrasp"] + [0, 0, 0.025]
        away = up + [0, 0.165, 0]
        if S["lcmd"][2] < up[2] - 0.003 and S["lcmd"][1] < S["lgrasp"][1] + 0.01:
            lgoal = up
            lv = 0.15
        else:
            lgoal = away
            lv = 0.3
        S["away"] = away
        if np.linalg.norm(S["lcmd"] - away) < 0.002:
            S["lstage"] = 4
    elif ls == 4:  # hold away
        lgoal = S["away"]
        if S["pstage"] >= 7:
            S["lstage"] = 5
    elif ls == 5:  # return
        hx = dish[0] + S["lid_off"][0]
        hy = dish[1] + S["lid_off"][1]
        up = np.array([hx, hy, S["lgrasp"][2] + 0.025])
        S["rt"] = S.get("rt", 0) 
        if np.linalg.norm(S["lcmd"][:2] - up[:2]) > 0.0005 and S["rt"] == 0:
            lgoal = np.array([hx, hy, up[2]])
            lv = 0.3
            S["settle"] = t
        elif t - S["settle"] < 0.2 and S["rt"] == 0:
            lgoal = up
        else:
            S["rt"] = 1
            lgoal = np.array([hx, hy, S["lgrasp"][2]])
            lv = 0.09
            if S["lcmd"][2] < S["lgrasp"][2] + 0.0015:
                S["lstage"] = 6
                S["ltm"] = t
    elif ls == 6:
        lgoal = S["lgrasp"]
        S["lgrip"] = 0.04
        if t - S["ltm"] > 0.6:
            S["lstage"] = 7
    elif ls == 7:
        lgoal = S["lgrasp"] + [0, 0, 0.1]
        lv = 0.15
        S["lgrip"] = 0.04
    S["lcmd"] = step_to(S["lcmd"], lgoal, lv)

    # ---------- pour arm ----------
    ps = S["pstage"]
    pgoal = S["pcmd"]
    pv = 0.12
    fg = S["fgrasp"]
    if ps == 0:   # approach neck
        pgoal = fg
        if np.linalg.norm(pt - fg) < 0.004 and np.linalg.norm(S["pcmd"] - fg) < 0.001:
            S["pstage"] = 1
            S["tmark"] = t
    elif ps == 1:  # close
        S["pgrip"] = 0.004
        pgoal = fg
        if t - S["tmark"] > 0.8:
            S["pstage"] = 2
    elif ps == 2:  # lift and pre-tilt
        S["stage_pos"] = fg + [0, 0, 0.04]
        pgoal = S["stage_pos"]
        pv = 0.08
        S["phi"] = min(PRE, S["phi"] + math.radians(70) * dt)
        if S["pcmd"][2] > fg[2] + 0.038 and S["lstage"] >= 2 and S["phi"] >= PRE:
            S["pstage"] = 3   # signal lid to open
            S["tmark"] = t
    elif ps == 3:  # wait lid clear
        pgoal = S["stage_pos"]
        if lt[1] > S["lgrasp"][1] + 0.105 and lt[2] > S["lgrasp"][2] + 0.02:
            S["pstage"] = 4
            S["ptm"] = t
    elif ps == 4:  # approach + tilt + pour
        tgt_lip = np.array([dish[0], dish[1], LIPZ])
        phi = S["phi"]
        lipfix = tgt_lip - lip_rel(phi)
        lipfix[1] = dish[1] + S["fgrasp"][1] - flask[1] * 0 - S["fgrasp"][1] + (S["fy_off"])
        pgoal = lipfix
        pv = 0.45
        near = np.linalg.norm(S["pcmd"] - lipfix) < 0.012
        flow = liq["flow_ml_s"]
        if phi < math.radians(86):
            S["phi"] = min(math.radians(86), phi + math.radians(40) * dt) if (near or phi < math.radians(78)) else phi
        elif "flow_t" not in S:
            if near:
                S["phi"] = phi + math.radians(10) * dt
        else:
            err = FLOW - flow
            r = max(-30.0, min(15.0, KP * err))
            S["phi"] = phi + math.radians(r) * dt
        if flow > 0.01 and "flow_t" not in S:
            S["flow_t"] = t
            if DEBUG: print("flow start t=%.2f phi=%.1f" % (t, math.degrees(S["phi"])))
        if liq["dish_ml"] + LAG * flow >= TARGET:
            S["pstage"] = 5
            S["ptm"] = t
            if DEBUG: print("stop t=%.2f phi=%.1f dish=%.2f flow=%.2f" % (t, math.degrees(S["phi"]), liq["dish_ml"], flow))
    elif ps == 5:  # untilt to PRE while retreating
        S["phi"] = max(PRE, S["phi"] - math.radians(80) * dt)
        pgoal = S["stage_pos"]
        pv = 0.5
        if pt[0] > dish[0] + 0.075:
            S["pstage"] = 7
    elif ps == 6:  # back to stage
        pgoal = S["stage_pos"]
        pv = 0.45
        if pt[0] > S["stage_pos"][0] - 0.04:
            S["pstage"] = 7
    elif ps == 7:  # lid is returning; untilt
        pgoal = S["stage_pos"]
        S["phi"] = max(0.0, S["phi"] - math.radians(60) * dt)
        if S["lstage"] >= 6 and S["phi"] <= 0.0:
            S["pstage"] = 8
    elif ps == 8:  # put down
        pgoal = fg
        pv = 0.08
        if np.linalg.norm(S["pcmd"] - fg) < 0.001:
            S["pstage"] = 9
            S["tmark"] = t
    elif ps == 9:
        pgoal = fg
        S["pgrip"] = 0.035
        if t - S["tmark"] > 0.8:
            S["pstage"] = 10
    elif ps == 10:
        pgoal = fg + [0, -0.12, 0]
        pv = 0.1
        if np.linalg.norm(S["pcmd"] - pgoal) < 0.002:
            S["pstage"] = 11
            S["tmark"] = t
    elif ps == 11:
        pgoal = S["pcmd"]
        if t - S["tmark"] > 1.0:
            return None
    S["pcmd"] = step_to(S["pcmd"], pgoal, pv)
    pq = qmul(qaxis([0, 1, 0], -S["phi"]), S["pq0"])
    if DEBUG and int(round(t / dt)) % 25 == 0:
        print("t=%.1f ps=%d ls=%d phi=%.0f dish=%.1f flow=%.2f lidgap=%s open=%s" % (t, S["pstage"], S["lstage"], math.degrees(S["phi"]), liq["dish_ml"], liq["flow_ml_s"], np.round(pt - S["pcmd"], 3), obs["lid_seated"]))
    return {"pour": {"pos": S["pcmd"], "quat": pq, "grip": S["pgrip"]},
            "lid": {"pos": S["lcmd"], "quat": S["lq"], "grip": S["lgrip"]}}
