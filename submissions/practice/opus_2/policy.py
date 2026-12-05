"""Pour one agar plate.

Pour arm grips the flask neck from -Y and tips it about world X so the mouth points +Y; the lid arm
lifts the lid and carries it 15 cm toward +Y while the flask slides in over the dish. The pour is
closed-loop on the measured flow and on the volume that has left the flask. The flask slips a few
degrees in its grip when tipped, so the tool tilt is corrected with the measured flask tilt."""

import math
import numpy as np

S = {}
VERBOSE = True

# ---------------------------------------------------------------- parameters
LIP_X_OFF = -0.022      # lip x relative to dish centre (toward the flame)
LIP_Y_POUR = -0.012     # lip y relative to dish centre while pouring
LIP_Y_STAGE = -0.14    # lip y while waiting for the lid to clear
TH_STAGE = math.radians(84.0)   # flask tilt while waiting (flow starts near 90 deg)
TH_STOP = math.radians(78.0)    # tilt to go back to when the pour is done
TARGET_ML = 22.5
TAIL_S = 0.07           # expected extra volume = flow * TAIL_S after starting to tip back
FLOW_TARGET = 17.0
LID_AWAY = np.array([0.0, 0.15, 0.05])
LID_LIFT = 0.025
HOVER = 0.022          # lid tool height above its seated grasp height while aligning


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qx(phi):
    return np.array([math.cos(phi / 2), math.sin(phi / 2), 0.0, 0.0])


def Rx(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def quat_z(q):
    w, x, y, z = q
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def log(*a):
    if VERBOSE:
        print(*a)


def reset(info):
    S.clear()
    S["info"] = info
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    fl = info["labware"]["flask"]
    S["h_top"] = fl["height_m"]
    S["neck_r"] = fl["neck_outer_radius_m"]
    S["foot_r"] = fl["base_radius_m"]
    S["phase"] = "init"
    S["delta"] = 0.0


def flask_tool(th, L):
    """Tool pose putting the flask's lowest rim point at L with flask tilt th (mouth toward +Y)."""
    R = Rx(-th)
    pos = L + R @ (S["o"] - S["rim0"])
    quat = qmul(qx(-(th + S["delta"])), S["pq0"])
    return pos, quat


def lip_of(th, Lxy, zmin_lip=0.0):
    """Lip target at Lxy, raised as needed to keep the flask foot and the hand clear."""
    R = Rx(-th)
    rim = R @ S["rim0"]
    lz = S["clear"] + S["foot_r"] * math.sin(abs(th)) + rim[2]
    tool_rel = R @ (S["o"] - S["rim0"])
    lz2 = S["tool_zmin"] - tool_rel[2]
    return np.array([Lxy[0], Lxy[1], max(zmin_lip, lz, lz2)])


def pour_cmd(th, L, grip):
    pos, quat = flask_tool(th, L)
    return {"pos": pos, "quat": quat, "grip": grip}


def act(obs):
    t = obs["t"]
    ob = obs["objects"]
    liq = obs["liquid"]
    P = obs["arms"]["pour"]
    Ld = obs["arms"]["lid"]

    if S["phase"] == "init":
        S["pstart"] = np.array(P["tool_pos"])
        S["pq0"] = np.array(P["tool_quat"])
        S["lstart"] = np.array(Ld["tool_pos"])
        S["lq"] = np.array(Ld["tool_quat"])
        S["flask0"] = np.array(ob["flask"]["pos"])
        S["dish"] = np.array(ob["dish_base"]["pos"])
        lid = np.array(ob["dish_lid"]["pos"])
        S["lid0"] = lid
        S["lid_off"] = lid - S["dish"]          # seated lid relative to base
        S["grip_dz"] = 0.6 * S["skirt"]
        S["lid_down"] = np.array([lid[0], lid[1], lid[2] + S["grip_dz"]])
        S["rim0"] = np.array([0.0, S["neck_r"], S["h_top"]])
        S["clear"] = 0.03
        S["tool_zmin"] = 0.085
        S["ml0"] = liq["flask_ml"]
        S["phase"] = "reach"
        S["t0"] = t
        S["open_t"] = None
        log("START flask", S["flask0"], "dish", S["dish"], "lid", lid, "ml", S["ml0"])

    # slip of the flask in the grip: tool tilt minus flask tilt (both about world X)
    if S.get("grasped"):
        tz = quat_z(P["tool_quat"])
        tool_tilt = math.atan2(-tz[2], tz[1])
        up = ob["flask"]["up"]
        flask_tilt = math.atan2(up[1], up[2])
        d = tool_tilt - flask_tilt
        S["delta"] += 0.15 * (d - S["delta"])
        S["flask_tilt"] = flask_tilt

    if S["open_t"] is None and not obs["lid_seated"]:
        S["open_t"] = t

    out = {}
    ph = S["phase"]
    tp = t - S["t0"]
    lid_grip = S["lid_contact"] - 0.004
    pour_grip = S["pour_contact"] - 0.006
    dish = S["dish"]
    Lpour_xy = dish[:2] + [LIP_X_OFF, LIP_Y_POUR]
    Lstage_xy = dish[:2] + [LIP_X_OFF, LIP_Y_STAGE]
    lid_away = S["lid_down"] + np.array([0, 0, LID_LIFT]) + LID_AWAY
    lid_cmd = None

    if ph == "reach":
        tgt = np.array([S["flask0"][0], S["flask0"][1], S["pstart"][2]])
        out["pour"] = {"pos": S["pstart"] + (tgt - S["pstart"]) * smooth(tp / 1.0), "quat": S["pq0"], "grip": 0.035}
        lid_cmd = (S["lstart"] + (S["lid_down"] - S["lstart"]) * smooth(tp / 1.2), 0.04)
        if tp > 1.3:
            S["phase"], S["t0"] = "grasp", t
            S["ptgt"] = tgt
    elif ph == "grasp":
        out["pour"] = {"pos": S["ptgt"], "quat": S["pq0"], "grip": pour_grip}
        lid_cmd = (S["lid_down"], lid_grip if tp > 0.2 else 0.04)
        if tp > 0.6:
            S["o"] = S["ptgt"] - S["flask0"]
            S["grasped"] = True
            S["phase"], S["t0"] = "lift", t
    elif ph == "lift":
        p = S["ptgt"] + np.array([0, 0, 0.05]) * smooth(tp / 0.6)
        out["pour"] = {"pos": p, "quat": S["pq0"], "grip": pour_grip}
        lid_cmd = (S["lid_down"], lid_grip)
        if tp > 0.6:
            S["L_lift"] = S["flask0"] + np.array([0, 0, 0.05]) + S["rim0"]
            S["phase"], S["t0"] = "stage", t
    elif ph == "stage":
        T = 2.8
        sa = smooth(tp / 1.0)           # first slide toward -Y, slightly tipped
        sb = smooth((tp - 0.9) / 1.9)   # then over to the dish side, tipping to TH_STAGE
        th = math.radians(30.0) * sa + (TH_STAGE - math.radians(30.0)) * sb
        Lxy = np.array([S["L_lift"][0] + (Lstage_xy[0] - S["L_lift"][0]) * sb,
                        S["L_lift"][1] + (Lstage_xy[1] - S["L_lift"][1]) * sa])
        L = lip_of(th, Lxy, S["L_lift"][2] * (1 - sb))
        out["pour"] = pour_cmd(th, L, pour_grip)
        lid_cmd = (S["lid_down"], lid_grip)
        S["th"], S["L"] = th, L
        if tp > T + 0.4:
            log("STAGED t=%.2f th=%.1f flask_tilt=%.1f delta=%.1f L=%s flow=%.2f" % (
                t, math.degrees(th), math.degrees(S["flask_tilt"]), math.degrees(S["delta"]), L, liq["flow_ml_s"]))
            S["phase"], S["t0"] = "open", t
    elif ph == "open":
        lift = np.array([0, 0, LID_LIFT]) * smooth(tp / 0.18)
        lid_cmd = (S["lid_down"] + lift + LID_AWAY * smooth((tp - 0.14) / 0.42), lid_grip)
        s2 = smooth((tp - 0.24) / 0.42)
        Lxy = Lstage_xy + (Lpour_xy - Lstage_xy) * s2
        th = S["th"]
        L = lip_of(th, Lxy)
        out["pour"] = pour_cmd(th, L, pour_grip)
        S["L"] = L
        if tp > 0.68:
            log("OPENED t=%.2f lid=%s" % (t, np.round(ob["dish_lid"]["pos"], 4)))
            S["phase"], S["t0"] = "pour", t
            S["flowing"] = False
    elif ph == "pour":
        flow = liq["flow_ml_s"]
        poured = S["ml0"] - liq["flask_ml"]
        if not S["flowing"]:
            rate = math.radians(30.0) if tp > 0.08 else 0.0
            if flow > 1.0:
                S["flowing"] = True
                log("FLOW START t=%.2f th=%.1f flask_tilt=%.1f" % (t, math.degrees(S["th"]), math.degrees(S["flask_tilt"])))
        else:
            rate = math.radians(np.clip(1.5 * (FLOW_TARGET - flow), -20, 15))
        S["th"] = min(S["th"] + rate * 0.02, math.radians(120))
        L = lip_of(S["th"], Lpour_xy)
        out["pour"] = pour_cmd(S["th"], L, pour_grip)
        S["L"] = L
        lid_cmd = (lid_away, lid_grip)
        if int(round(t * 50)) % 5 == 0:
            log("POUR t=%.2f th=%.1f ft=%.1f dl=%.1f flow=%.2f poured=%.2f dish=%.2f spill=%.2f" % (
                t, math.degrees(S["th"]), math.degrees(S["flask_tilt"]), math.degrees(S["delta"]), flow, poured,
                liq["dish_ml"], liq["spilled_ml"]))
        if poured >= TARGET_ML - flow * TAIL_S or tp > 4.0:
            log("STOP t=%.2f th=%.1f poured=%.2f flow=%.2f" % (t, math.degrees(S["th"]), poured, flow))
            S["phase"], S["t0"] = "untip", t
            S["th_stop"] = S["th"]
    elif ph == "untip":
        th = S["th_stop"] + (TH_STOP - S["th_stop"]) * smooth(tp / 0.2)
        S["th"] = th
        flow = liq["flow_ml_s"]
        L = lip_of(th, Lpour_xy)
        out["pour"] = pour_cmd(th, L, pour_grip)
        S["L"] = L
        lid_cmd = (lid_away, lid_grip)
        if (tp > 0.15 and flow < 0.01) or tp > 0.7:
            log("UNTIPPED t=%.2f flow=%.2f dish=%.2f" % (t, flow, liq["dish_ml"]))
            S["phase"], S["t0"] = "retreat", t
            S["L_r0"] = L
    elif ph == "retreat":
        s = smooth(tp / 0.45)
        th = S["th"]
        Lxy = S["L_r0"][:2] + (Lstage_xy - S["L_r0"][:2]) * s
        L = lip_of(th, Lxy)
        out["pour"] = pour_cmd(th, L, pour_grip)
        S["L"] = L
        hover = S["lid_down"] + np.array([0, 0, HOVER])
        lid_cmd = (lid_away + (hover - lid_away) * smooth((tp - 0.08) / 0.48), lid_grip)
        S["lid_tool_cmd"] = lid_cmd[0].copy()
        if tp > 0.58:
            S["phase"], S["t0"] = "align", t
            S["lid_corr"] = np.zeros(2)
    elif ph == "align":
        # servo the lid over its seat before putting it down
        out["pour"] = pour_cmd(S["th"], S["L"], pour_grip)
        target = S["dish"][:2] + S["lid_off"][:2]
        lid_xy = np.array(ob["dish_lid"]["pos"][:2])
        err = target - lid_xy
        prev = S.get("lid_prev", lid_xy)
        vel = np.linalg.norm(lid_xy - prev) / 0.02
        S["lid_prev"] = lid_xy
        if np.linalg.norm(err) < 0.004 and vel < 0.03:
            S["lid_corr"] += 0.08 * err
        hover = S["lid_down"] + np.array([0, 0, HOVER])
        cmd = hover.copy()
        cmd[:2] = target + S["lid_corr"] + (S["lid_down"][:2] - S["lid0"][:2])
        lid_cmd = (cmd, lid_grip)
        S["lid_tool_cmd"] = cmd
        if (np.linalg.norm(err) < 0.0007 and vel < 0.01 and tp > 0.06) or tp > 0.6:
            log("ALIGNED t=%.2f err=%.4f vel=%.4f" % (t, np.linalg.norm(err), vel))
            S["phase"], S["t0"] = "seat", t
    elif ph == "seat":
        out["pour"] = pour_cmd(S["th"], S["L"], pour_grip)
        cmd = S["lid_tool_cmd"].copy()
        cmd[2] = S["lid_down"][2] + HOVER * (1 - smooth(tp / 0.25))
        release = ("rel_t" in S) or (obs["lid_seated"] and tp > 0.27) or tp > 0.45
        if release and "rel_t" not in S:
            S["rel_t"] = t
            log("RELEASE t=%.2f seated=%s lid=%s open_for=%.2f" % (t, obs["lid_seated"], np.round(ob["dish_lid"]["pos"], 4), t - S["open_t"]))
        lid_cmd = (cmd, 0.04 if release else lid_grip)
        if "rel_t" in S and t - S["rel_t"] > 0.2:
            S["phase"], S["t0"] = "return", t
            S["th_r"], S["L_r"] = S["th"], S["L"]
            S["lid_rel"] = cmd
    elif ph == "return":
        up1 = S["lid_rel"] + np.array([0, 0, 0.04])
        far = np.array([S["lid_rel"][0], S["lid_rel"][1] + 0.25, 0.20])
        if tp < 0.3:
            lc = S["lid_rel"] + (up1 - S["lid_rel"]) * smooth(tp / 0.3)
        else:
            lc = up1 + (far - up1) * smooth((tp - 0.3) / 0.8)
        lid_cmd = (lc, 0.04)
        T = 2.4
        s = smooth((tp - 0.2) / T)
        th = S["th_r"] * (1 - s)
        Lend = S["flask0"] + S["rim0"] + np.array([0, 0, 0.004])
        Lxy = S["L_r"][:2] + (Lend[:2] - S["L_r"][:2]) * s
        zmin = S["L_r"][2] + (Lend[2] + 0.04 - S["L_r"][2]) * s
        L = lip_of(th, Lxy, zmin)
        S["L"] = L
        out["pour"] = pour_cmd(th, L, pour_grip)
        S["far"] = far
        if tp > T + 0.5:
            S["phase"], S["t0"] = "lower", t
            S["Lend"] = Lend
    elif ph == "lower":
        Lend = S["Lend"]
        L = Lend + np.array([0, 0, 0.04]) * (1 - smooth(tp / 0.8))
        out["pour"] = pour_cmd(0.0, L, pour_grip if tp < 1.0 else 0.035)
        lid_cmd = (S["far"], 0.04)
        if tp > 1.4:
            S["phase"], S["t0"] = "leave", t
            S["pend"] = out["pour"]["pos"]
            S["pqend"] = out["pour"]["quat"]
    elif ph == "leave":
        pos = S["pend"] + np.array([0, -0.10, 0.02]) * smooth(tp / 0.6)
        out["pour"] = {"pos": pos, "quat": S["pqend"], "grip": 0.035}
        lid_cmd = (S["far"], 0.04)
        if tp > 0.9:
            log("DONE t=%.2f flask=%s up=%s dish=%.2f spill=%.2f flask_ml=%.2f seated=%s" % (
                t, np.round(ob["flask"]["pos"], 4), np.round(ob["flask"]["up"], 3), liq["dish_ml"], liq["spilled_ml"],
                liq["flask_ml"], obs["lid_seated"]))
            return None

    if lid_cmd is not None:
        out["lid"] = {"pos": lid_cmd[0], "quat": S["lq"], "grip": lid_cmd[1]}
    return out
