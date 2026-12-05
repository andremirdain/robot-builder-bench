"""Pour one agar plate: lid arm lifts the lid aside, pour arm tips the flask over the dish near the flame."""

import math
import numpy as np

S = {}

# ---------------------------------------------------------------- parameters
P = dict(
    lift_z=0.25,          # tool z while carrying the upright flask
    stage_tilt=85.0,      # deg, tilt held while waiting outside the dish
    stage_lip=(0.445, 0.0, 0.14),
    pour_lip_dx=0.005,    # lip x relative to dish centre while pouring
    pour_lip_z=0.12,
    ramp_dps=6.0,
    approach_tilt=88.5,   # deg reached at the end of the approach (flow starts near 89-90)
    flow_target=15.0,      # mL/s while pouring
    kflow=1.5,            # deg/s per mL/s error
    target_ml=21.8,
    lag_s=0.06,            # stop when dish + flow*lag >= target
    lid_aside_y=0.17,
    lid_aside_dz=0.06,
    t_open=4.6,
    verbose=False,
)

H_RIM = 0.18
R_LIP = 0.016


# ---------------------------------------------------------------- helpers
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
    return np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * axis])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def lerp(a, b, s):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * s


def axis_of(theta_deg):
    th = math.radians(theta_deg)
    a = np.array([-math.sin(th), 0.0, math.cos(th)])   # flask axis foot->neck
    n = np.array([-math.cos(th), 0.0, -math.sin(th)])  # lower side, perpendicular
    return a, n


def lip_offset(theta_deg):
    """lip - grip point, for a flask gripped at height H_G and tipped theta about world Y towards -X."""
    a, n = axis_of(theta_deg)
    return (H_RIM - S["hg"]) * a + R_LIP * n


def lip_meas(obs):
    f = obs["objects"]["flask"]
    up = np.asarray(f["up"], float)
    d = np.array([0.0, 0.0, -1.0]) - (-up[2]) * up
    nd = np.linalg.norm(d)
    n = d / nd if nd > 1e-6 else np.zeros(3)
    return np.asarray(f["pos"], float) + H_RIM * up + R_LIP * n


def tilt_meas(obs):
    up = obs["objects"]["flask"]["up"]
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def pour_cmd(theta, tool, grip):
    q = qmul(qaxis([0, 1, 0], -math.radians(theta)), S["q0p"])
    return {"pos": [float(v) for v in tool], "quat": [float(v) for v in q], "grip": grip}


def log(*a):
    if P["verbose"]:
        print(*a)


# ---------------------------------------------------------------- episode
def reset(info):
    S.clear()
    S["cp"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["cl"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["target"] = info["numbers"]["target_ml"]


def act(obs):
    t = obs["t"]
    if "q0p" not in S:
        S["q0p"] = np.asarray(obs["arms"]["pour"]["tool_quat"], float)
        S["q0l"] = np.asarray(obs["arms"]["lid"]["tool_quat"], float)
        S["p0p"] = np.asarray(obs["arms"]["pour"]["tool_pos"], float)
        S["p0l"] = np.asarray(obs["arms"]["lid"]["tool_pos"], float)
        f = np.asarray(obs["objects"]["flask"]["pos"], float)
        S["flask0"] = f
        S["hg"] = S["p0p"][2] - f[2]
        S["grasp_p"] = np.array([f[0], f[1], S["p0p"][2]])
        lid = np.asarray(obs["objects"]["dish_lid"]["pos"], float)
        S["dish"] = np.asarray(obs["objects"]["dish_base"]["pos"], float)
        S["lid_grasp"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
        S["phase"] = "pre"
        S["theta"] = P["stage_tilt"]
        log("hg", S["hg"], "flask", f, "dish", S["dish"])

    gp_closed = S["cp"] - 0.006
    gl_closed = S["cl"] - 0.004
    out = {}

    # ------------------------------------------------ pour arm
    lift = S["grasp_p"] + [0, 0, P["lift_z"] - S["grasp_p"][2]]
    stage_tool = np.asarray(P["stage_lip"], float) + [0, S["dish"][1], 0] - lip_offset(P["stage_tilt"])
    pour_lip = np.array([S["dish"][0] + P["pour_lip_dx"], S["dish"][1], P["pour_lip_z"]])
    ph = S["phase"]

    if ph == "pre":
        if t < 1.0:
            out["pour"] = pour_cmd(0, lerp(S["p0p"], S["grasp_p"], smooth(t / 0.9)), 0.035)
        elif t < 1.5:
            out["pour"] = pour_cmd(0, S["grasp_p"], gp_closed)
        elif t < 2.5:
            out["pour"] = pour_cmd(0, lerp(S["grasp_p"], lift, smooth((t - 1.5) / 1.0)), gp_closed)
        else:
            s = smooth((t - 2.5) / 1.9)
            th = P["stage_tilt"] * s
            out["pour"] = pour_cmd(th, lerp(lift, stage_tool, s), gp_closed)
            if t >= P["t_open"] + 0.45:
                S["phase"] = "approach"
                S["t_ph"] = t
    if ph == "approach":
        s = smooth((t - S["t_ph"]) / 0.6)
        lip = lerp(np.asarray(P["stage_lip"]) + [0, S["dish"][1], 0], pour_lip, s)
        S["theta"] = P["stage_tilt"] + (P["approach_tilt"] - P["stage_tilt"]) * smooth(((t - S["t_ph"]) - 0.3) / 0.3)
        out["pour"] = pour_cmd(S["theta"], lip - lip_offset(S["theta"]), gp_closed)
        if s >= 1.0:
            S["phase"] = "pour"
            S["t_ph"] = t
            S["flowing"] = False
    if ph == "pour":
        liq = obs["liquid"]
        flow = liq["flow_ml_s"]
        dt = 0.02
        if flow > 0.5:
            S["flowing"] = True
        if not S["flowing"]:
            S["theta"] += P["ramp_dps"] * dt
        else:
            S["theta"] += P["kflow"] * (P["flow_target"] - flow) * dt
        S["theta"] = min(S["theta"], 135.0)
        out["pour"] = pour_cmd(S["theta"], pour_lip - lip_offset(S["theta"]), gp_closed)
        if int(t * 50) % 5 == 0:
            log("POUR t=%.2f cmd=%.1f meas=%.1f flow=%.2f dish=%.2f spill=%.2f lip=%s tool=%s" % (
                t, S["theta"], tilt_meas(obs), flow, liq["dish_ml"], liq["spilled_ml"],
                np.round(lip_meas(obs), 3), np.round(obs["arms"]["pour"]["tool_pos"], 3)))
        if liq["dish_ml"] + flow * P["lag_s"] >= P["target_ml"]:
            S["phase"] = "untilt"
            S["t_ph"] = t
            S["theta_end"] = S["theta"]
    if ph == "untilt":
        s = smooth((t - S["t_ph"]) / 0.3)
        th = S["theta_end"] + (P["stage_tilt"] - S["theta_end"]) * s
        out["pour"] = pour_cmd(th, pour_lip - lip_offset(th), gp_closed)
        if int(t * 50) % 5 == 0:
            liq = obs["liquid"]
            log("UNTILT t=%.2f meas=%.1f flow=%.2f dish=%.2f spill=%.2f" % (
                t, tilt_meas(obs), liq["flow_ml_s"], liq["dish_ml"], liq["spilled_ml"]))
        if s >= 1.0 or (tilt_meas(obs) < 87.0 and obs["liquid"]["flow_ml_s"] < 0.05):
            S["phase"] = "retreat"
            S["t_ph"] = t
    if ph == "retreat":
        s = smooth((t - S["t_ph"]) / 0.4)
        back = np.array([S["dish"][0] + 0.115, S["dish"][1], 0.15])
        lip = lerp(pour_lip, back, s)
        out["pour"] = pour_cmd(P["stage_tilt"], lip - lip_offset(P["stage_tilt"]), gp_closed)
        if s >= 1.0:
            S["phase"] = "home"
            S["t_ph"] = t
            S["home_from"] = lip - lip_offset(P["stage_tilt"])
            liq = obs["liquid"]
            log("RETREATED t=%.2f flow=%.2f dish=%.2f spill=%.2f" % (t, liq["flow_ml_s"], liq["dish_ml"], liq["spilled_ml"]))
    if ph == "home":
        tt = t - S["t_ph"]
        low = S["grasp_p"] + [0, 0, 0.002]
        if tt < 2.0:
            s = smooth(tt / 2.0)
            out["pour"] = pour_cmd(P["stage_tilt"] * (1 - s), lerp(S["home_from"], lift, s), gp_closed)
        elif tt < 3.2:
            out["pour"] = pour_cmd(0, lerp(lift, low, smooth((tt - 2.0) / 1.1)), gp_closed)
        elif tt < 3.8:
            out["pour"] = pour_cmd(0, low, 0.035)
        elif tt < 5.0:
            out["pour"] = pour_cmd(0, lerp(low, low + [0, -0.12, 0.02], smooth((tt - 3.8) / 1.1)), 0.035)
        else:
            S["pour_done"] = True
            out["pour"] = pour_cmd(0, low + [0, -0.12, 0.02], 0.035)

    # ------------------------------------------------ lid arm
    g = S["lid_grasp"]
    up1 = g + [0, 0, 0.03]
    aside = g + [0, P["lid_aside_y"], P["lid_aside_dz"]]
    if "lid_phase" not in S:
        S["lid_phase"] = "grasp"
    lp = S["lid_phase"]
    if lp == "grasp":
        if t < 1.5:
            pos, grip = lerp(S["p0l"], g, smooth(t / 1.3)), 0.04
        elif t < P["t_open"]:
            pos, grip = g, gl_closed
        else:
            S["lid_phase"] = "open"
            S["t_lid"] = t
            pos, grip = g, gl_closed
    if lp == "open":
        tt = t - S["t_lid"]
        if tt < 0.25:
            pos = lerp(g, up1, smooth(tt / 0.25))
        else:
            pos = lerp(up1, aside, smooth((tt - 0.25) / 0.6))
        grip = gl_closed
        if S["phase"] in ("home",) or (S["phase"] == "retreat" and t - S["t_ph"] > 0.15):
            S["lid_phase"] = "close"
            S["t_lid"] = t
            S["lid_from"] = pos
    if lp == "close":
        tt = t - S["t_lid"]
        if tt < 0.5:
            pos = lerp(S["lid_from"], up1, smooth(tt / 0.5))
        else:
            pos = lerp(up1, g, smooth((tt - 0.5) / 0.25))
        grip = gl_closed
        if tt > 1.2:
            S["lid_phase"] = "release"
            S["t_lid"] = t
            log("LID back t=%.2f seated=%s" % (t, obs["lid_seated"]))
    if lp == "release":
        tt = t - S["t_lid"]
        if tt < 0.5:
            pos, grip = g, 0.04
        else:
            pos, grip = lerp(g, g + [0, 0, 0.12], smooth((tt - 0.5) / 1.0)), 0.04
        if tt > 1.6:
            S["lid_done"] = True
    out["lid"] = {"pos": [float(v) for v in pos], "quat": [float(v) for v in S["q0l"]], "grip": grip}

    if S.get("lid_done") and S.get("pour_done"):
        return None
    if t > 59.0:
        return None
    return out
