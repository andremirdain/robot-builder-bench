"""Pour one agar plate: lid arm lifts the lid aside, pour arm tips the flask over the dish.

Sequence
  prep     lid arm grips the lid; pour arm grips the flask neck, lifts it, pre-tilts it to 80 deg
           in place and parks it at a staging pose 10 cm (+X) beyond the pour pose.
  lift     lid arm lifts the lid 1.5 cm, then carries it 14.5 cm towards +Y (out of the way).
  approach once the lid hand is clear, the flask moves in so its lip sits over the dish
           (on the +X side of the dish centre, within 10 cm of the flame), tilting to 83 deg.
  search   tilt slowly until agar flows.
  pour     tilt is servoed on the measured flow rate; cut when ~22.5 mL has left the flask.
  cut      untilt 5 deg below the onset angle; wait for the flow to stop (lip still over dish).
  retreat  flask backs off to staging; lid comes back as soon as the pour hand is clear.
  close    lid lowered onto its seat (xy corrected from observation), released, arm withdrawn.
  return   flask raised, untilted, lowered onto its original spot, released, hand withdrawn.
"""

import math
import numpy as np

S = {}

# ----------------------------------------------------------------------------- maths helpers


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def qmat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def qy(a):
    """World rotation about +Y by angle a (rad)."""
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def glide(a, b, t, T):
    return a + (b - a) * smooth(t / T)


def arr(v):
    return np.array(v, dtype=float)


# ----------------------------------------------------------------------------- constants

PRE_TILT = 80.0        # deg, parked tilt (model onset ~86.5-90 deg)
APPROACH_TILT = 85.5   # deg, reached as the lip arrives over the dish
FAST_UNTIL = 87.0      # deg, search fast up to here, then slowly
MAX_TILT = 106.0
POUR_Z = 0.145         # tool height while pouring (pour hand clears the dish by ~2 cm)
LIFT_Z = 0.05          # flask lift above its grasp height before tilting
STAGE_DX = 0.10        # staging offset (+X) of the lip from the pour lip target
LIP_DX = 0.010         # pour lip target relative to dish centre (+X, towards the flask)
LID_SIDE = 0.145       # lid carried this far towards +Y while open
LID_UP1 = 0.015
LID_UP2 = 0.015
TARGET_ML = 23.0       # agar to deliver into the dish
Q_TARGET = 25.0        # mL/s
FLOW_ON = 0.3          # mL/s counts as flowing
MAX_OPEN_POUR = 3.5    # s of open time after which pouring is cut regardless


def reset(info):
    S.clear()
    S["info"] = info
    lab = info["labware"]
    S["H"] = lab["flask"]["height_m"]
    S["rN"] = lab["flask"]["neck_inner_radius_m"]
    S["skirt"] = lab["dish"]["lid_height_m"]
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["flame_r"] = info["numbers"]["flame_radius_m"]
    S["dt"] = info["control_dt_s"]


# ----------------------------------------------------------------------------- pour arm geometry


def tool_R(theta_deg):
    return qmat(qmul(qy(-math.radians(theta_deg)), S["q_pour0"]))


def tool_quat(theta_deg):
    return qmul(qy(-math.radians(theta_deg)), S["q_pour0"])


def lip_offset(theta_deg):
    """Lip position relative to the tool point for a commanded tilt."""
    Rt = tool_R(theta_deg)
    Rf = Rt @ S["R_rel"]
    u = Rf[:, 2]
    fo = Rt @ S["p_rel"]
    v = np.array([0.0, 0.0, -1.0]) + u[2] * u
    n = np.linalg.norm(v)
    v = v / n if n > 1e-6 else np.array([-1.0, 0.0, 0.0])
    return fo + S["H"] * u + S["rN"] * v


def tool_for_lip(lip_xy, theta_deg, z):
    off = lip_offset(theta_deg)
    c = S.get("lip_corr", np.zeros(2))
    return np.array([lip_xy[0] - off[0] + c[0], lip_xy[1] - off[1] + c[1], z])


def measured_lip(obs):
    f = obs["objects"]["flask"]
    p, u = arr(f["pos"]), arr(f["up"])
    v = np.array([0.0, 0.0, -1.0]) + u[2] * u
    n = np.linalg.norm(v)
    v = v / n if n > 1e-6 else np.array([-1.0, 0.0, 0.0])
    return p + S["H"] * u + S["rN"] * v


def measured_tilt(obs):
    u = obs["objects"]["flask"]["up"]
    return math.degrees(math.atan2(-u[0], u[2]))


# ----------------------------------------------------------------------------- main


def init(obs):
    S["t0"] = obs["t"]
    S["lid_start"] = arr(obs["arms"]["lid"]["tool_pos"])
    S["lid_q"] = arr(obs["arms"]["lid"]["tool_quat"])
    S["pour_start"] = arr(obs["arms"]["pour"]["tool_pos"])
    S["q_pour0"] = arr(obs["arms"]["pour"]["tool_quat"])
    o = obs["objects"]
    S["dish0"] = arr(o["dish_base"]["pos"])
    S["lid0"] = arr(o["dish_lid"]["pos"])
    S["flask0"] = arr(o["flask"]["pos"])
    S["flame"] = arr(o["flame"])
    S["seat_off"] = (S["lid0"] - S["dish0"])[:2]
    lid = S["lid0"]
    S["lid_grasp"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    S["pour_grasp"] = np.array([S["flask0"][0], S["flask0"][1], S["pour_start"][2]])
    d = S["dish0"]
    lip = np.array([d[0] + LIP_DX, d[1]])
    fl = S["flame"][:2]
    dist = np.linalg.norm(lip - fl)
    if dist > 0.091:
        lip = fl + (lip - fl) * (0.091 / dist)
    S["lip_pour"] = lip
    S["lip_stage"] = lip + np.array([STAGE_DX, 0.0])
    S["phase"] = "prep"
    S["pt"] = obs["t"]
    S["theta"] = 0.0
    S["lid_phase"] = "grasp"
    S["lt"] = obs["t"]
    S["lid_cmd"] = S["lid_start"].copy()
    S["pour_cmd"] = S["pour_start"].copy()
    S["pour_grip"] = 0.035
    S["lid_grip"] = 0.04
    S["open_t0"] = None
    S["poured_net"] = 0.0
    S["log_t"] = -1.0
    S["cap"] = 180.0


def set_phase(name, obs):
    S["phase"] = name
    S["pt"] = obs["t"]
    S["phase_start_pour"] = S["pour_cmd"].copy()
    S["phase_start_theta"] = S["theta"]
    print("t=%.2f phase %s  dish=%.1f flask=%.1f spill=%.2f tilt=%.1f" % (
        obs["t"], name, obs["liquid"]["dish_ml"], obs["liquid"]["flask_ml"],
        obs["liquid"]["spilled_ml"], measured_tilt(obs)))


def set_lid_phase(name, obs):
    S["lid_phase"] = name
    S["lt"] = obs["t"]
    S["lid_phase_start"] = S["lid_cmd"].copy()
    print("t=%.2f lid %s  seated=%s" % (obs["t"], name, obs["lid_seated"]))


def lid_seat_target(obs):
    """Tool xy that puts the held lid on its seat, from the observed lid-in-hand offset."""
    base = arr(obs["objects"]["dish_base"]["pos"])[:2]
    lid = arr(obs["objects"]["dish_lid"]["pos"])[:2]
    tool = arr(obs["arms"]["lid"]["tool_pos"])[:2]
    want_lid = base + S["seat_off"]
    return want_lid - (lid - tool)


def lid_arm(obs):
    t = obs["t"] - S["lt"]
    ph = S["lid_phase"]
    lid_tool = arr(obs["arms"]["lid"]["tool_pos"])
    grip_closed = S["lid_contact"] - 0.004
    if ph == "grasp":
        S["lid_cmd"] = glide(S["lid_start"], S["lid_grasp"], t, 1.4)
        S["lid_grip"] = 0.04 if t < 1.5 else grip_closed
        if t > 2.0:
            set_lid_phase("held", obs)
    elif ph == "held":
        S["lid_grip"] = grip_closed
    elif ph == "lift":
        g = S["lid_grasp"]
        up1 = g + np.array([0.0, 0.0, LID_UP1])
        hold = g + np.array([0.0, LID_SIDE, LID_UP1 + LID_UP2])
        S["lid_hold"] = hold
        if t < 0.22:
            S["lid_cmd"] = glide(g, up1, t, 0.22)
        else:
            S["lid_cmd"] = glide(up1, hold, t - 0.22, 0.45)
        S["lid_grip"] = grip_closed
    elif ph == "return":
        S["lid_grip"] = grip_closed
        g = S["lid_grasp"]
        xy = lid_seat_target(obs) if t > 0.3 else g[:2]
        above = np.array([xy[0], xy[1], g[2] + 0.012])
        p = glide(S["lid_phase_start"], above, t, 0.4)
        # never let the lid hand back over the dish while the pour hand is still there
        pour_x = obs["arms"]["pour"]["tool_pos"][0]
        if pour_x < S["dish0"][0] + 0.105:
            p[1] = max(p[1], S["dish0"][1] + 0.125)
        S["lid_cmd"] = p
        if t > 0.4 and np.linalg.norm(lid_tool[:2] - xy) < 0.004 and pour_x >= S["dish0"][0] + 0.105:
            set_lid_phase("lower", obs)
        elif t > 1.5 and pour_x >= S["dish0"][0] + 0.105:
            set_lid_phase("lower", obs)
    elif ph == "lower":
        S["lid_grip"] = grip_closed
        g = S["lid_grasp"]
        xy = lid_seat_target(obs)
        a = S["lid_phase_start"]
        z = glide(a[2], g[2] + 0.0005, t, 0.25)
        S["lid_cmd"] = np.array([xy[0], xy[1], z])
        if t > 0.4 and (obs["lid_seated"] or t > 0.9):
            set_lid_phase("release", obs)
    elif ph == "release":
        S["lid_grip"] = 0.04
        if t > 0.35:
            set_lid_phase("away", obs)
    elif ph == "away":
        S["lid_grip"] = 0.04
        a = S["lid_phase_start"]
        up = a + np.array([0.0, 0.0, 0.10])
        far = a + np.array([0.0, 0.25, 0.25])
        if t < 0.6:
            S["lid_cmd"] = glide(a, up, t, 0.6)
        else:
            S["lid_cmd"] = glide(up, far, t - 0.6, 0.8)
        if t > 1.4:
            set_lid_phase("parked", obs)
    elif ph == "parked":
        S["lid_grip"] = 0.04


def act(obs):
    if "phase" not in S:
        init(obs)
    t_abs = obs["t"]
    t = t_abs - S["pt"]
    liq = obs["liquid"]
    Q = liq["flow_ml_s"]
    dt = S["dt"]
    ph = S["phase"]
    pour_tool = arr(obs["arms"]["pour"]["tool_pos"])
    lid_tool = arr(obs["arms"]["lid"]["tool_pos"])
    closed = S["pour_contact"] - 0.004
    open_el = (t_abs - S["open_t0"]) if S["open_t0"] is not None else 0.0

    # ---- safety: agar flowing before the lip is in place lowers the tilt ceiling
    if Q > FLOW_ON and ph in ("prep", "lift", "approach"):
        lip = measured_lip(obs)
        if ph == "approach" and np.linalg.norm(lip[:2] - S["flame"][:2]) < 0.095:
            S["theta_on"] = measured_tilt(obs)
            S["flask_at_on"] = liq["flask_ml"]
            S["spill_at_on"] = liq["spilled_ml"]
            set_phase("pour", obs)
            ph = "pour"
        else:
            S["cap"] = min(S["cap"], measured_tilt(obs) - 3.0)

    if ph == "prep":
        g, s0 = S["pour_grasp"], S["pour_start"]
        if t < 1.0:
            S["pour_cmd"] = glide(s0, g, t, 1.0)
            S["pour_grip"] = 0.035
        elif t < 1.5:
            S["pour_cmd"] = g.copy()
            S["pour_grip"] = closed
        else:
            S["pour_grip"] = closed
            if "R_rel" not in S:
                Rt = qmat(arr(obs["arms"]["pour"]["tool_quat"]))
                f = obs["objects"]["flask"]
                S["p_rel"] = Rt.T @ (arr(f["pos"]) - pour_tool)
                S["R_rel"] = Rt.T @ qmat(arr(f["quat"]))
                S["grasp_tool_z_minus_foot"] = pour_tool[2] - f["pos"][2]
                # command orientation relative to the actual grasp orientation
                S["q_pour0"] = arr(obs["arms"]["pour"]["tool_quat"])
                S["lifted"] = g + np.array([0.02, 0.0, LIFT_Z])
            lifted = S["lifted"]
            if t < 2.1:
                S["pour_cmd"] = glide(g, lifted, t - 1.5, 0.6)
            elif t < 3.7:
                S["theta"] = PRE_TILT * smooth((t - 2.1) / 1.6)
                S["pour_cmd"] = lifted.copy()
            else:
                S["theta"] = PRE_TILT
                stage = tool_for_lip(S["lip_stage"], PRE_TILT, POUR_Z)
                S["stage_tool"] = stage
                S["pour_cmd"] = glide(lifted, stage, t - 3.7, 0.9)
                ready = (t > 4.8 and S["lid_phase"] == "held"
                         and np.linalg.norm(pour_tool - stage) < 0.01)
                if ready or t > 7.0:
                    S["open_t0"] = t_abs
                    set_lid_phase("lift", obs)
                    set_phase("lift", obs)
    elif ph == "lift":
        S["pour_grip"] = closed
        S["theta"] = PRE_TILT
        S["pour_cmd"] = S["stage_tool"].copy()
        if lid_tool[1] >= S["dish0"][1] + 0.10 or t > 1.2:
            S["prog"] = 0.0
            set_phase("approach", obs)
    elif ph == "approach":
        S["pour_grip"] = closed
        T = 0.42
        # do not enter the space over the dish until the lid hand is well clear
        if S["prog"] < 0.2 or lid_tool[1] >= S["dish0"][1] + 0.12:
            S["prog"] = min(1.0, S["prog"] + dt / T)
        s = smooth(S["prog"])
        # 80 -> 84 deg on most of the way, -> 85.5 deg only as the lip comes in near the flame
        if s < 0.85:
            th = PRE_TILT + (84.0 - PRE_TILT) * (s / 0.85)
        else:
            th = 84.0 + (APPROACH_TILT - 84.0) * ((s - 0.85) / 0.15)
        S["theta"] = th
        lip = S["lip_stage"] + (S["lip_pour"] - S["lip_stage"]) * s
        S["pour_cmd"] = tool_for_lip(lip, th, POUR_Z)
        if S["prog"] >= 1.0 and t > T + 0.05:
            set_phase("search", obs)
    elif ph == "search":
        S["pour_grip"] = closed
        rate = 12.0 if S["theta"] < S.get("fast_until", FAST_UNTIL) else 6.0
        S["theta"] = min(MAX_TILT, S["theta"] + rate * dt)
        S["pour_cmd"] = tool_for_lip(S["lip_pour"], S["theta"], POUR_Z)
        if Q > FLOW_ON:
            if "flask_at_on" not in S:
                S["theta_on"] = measured_tilt(obs)
                S["flask_at_on"] = liq["flask_ml"]
                S["spill_at_on"] = liq["spilled_ml"]
            set_phase("pour", obs)
        elif S["theta"] >= MAX_TILT or open_el > MAX_OPEN_POUR:
            S["theta_on"] = S["theta"]
            set_phase("cut", obs)
    elif ph == "pour":
        S["pour_grip"] = closed
        poured = S["flask_at_on"] - liq["flask_ml"]
        spill = liq["spilled_ml"] - S["spill_at_on"]
        net = poured - max(0.0, spill)
        rate = 1.0 + 6.0 * (Q_TARGET - Q) / Q_TARGET
        rate = min(4.0, max(-8.0, rate))
        S["theta"] = min(MAX_TILT, S["theta"] + rate * dt)
        S["pour_cmd"] = tool_for_lip(S["lip_pour"], S["theta"], POUR_Z)
        if t_abs - S.get("log_t", -1) > 0.1:
            S["log_t"] = t_abs
            print("  t=%.2f Q=%.1f poured=%.1f spill=%.2f dish=%.1f tilt=%.1f cmd=%.1f" % (
                t_abs, Q, poured, spill, liq["dish_ml"], measured_tilt(obs), S["theta"]))
        lip_far = np.linalg.norm(measured_lip(obs)[:2] - S["flame"][:2]) > 0.098
        if net >= TARGET_ML - min(2.0, 0.07 * Q) or open_el > MAX_OPEN_POUR or lip_far:
            S["net_at_cut"] = net
            set_phase("cut", obs)
    elif ph == "cut":
        S["pour_grip"] = closed
        if "cut_theta" not in S:
            S["cut_theta"] = min(S["theta"], S.get("theta_on", S["theta"])) - 5.0
        S["theta"] = S["cut_theta"]
        S["pour_cmd"] = tool_for_lip(S["lip_pour"], S["theta"], POUR_Z)
        if Q < 0.05:
            S["dry"] = S.get("dry", 0.0) + dt
        else:
            S["dry"] = 0.0
        if (t > 0.2 and S["dry"] >= 0.1) or t > 1.5:
            net = (S["flask_at_on"] - liq["flask_ml"]) - max(0.0, liq["spilled_ml"] - S["spill_at_on"]) \
                if "flask_at_on" in S else 0.0
            if ("flask_at_on" in S and net < TARGET_ML - 2.0 and open_el < MAX_OPEN_POUR - 0.6
                    and S.get("resumes", 0) < 2):
                # cut too early (a surge): pour again from just below the onset angle
                S["resumes"] = S.get("resumes", 0) + 1
                S.pop("cut_theta", None)
                S["fast_until"] = S["theta_on"] - 1.0
                S["dry"] = 0.0
                set_phase("search", obs)
            else:
                set_phase("retreat", obs)
    elif ph == "retreat":
        S["pour_grip"] = closed
        T = 0.3
        s = smooth(t / T)
        th = S["phase_start_theta"] + (78.0 - S["phase_start_theta"]) * s
        S["theta"] = th
        lip = S["lip_pour"] + (S["lip_stage"] - S["lip_pour"]) * s
        S["pour_cmd"] = tool_for_lip(lip, th, POUR_Z)
        if S["lid_phase"] == "lift":
            set_lid_phase("return", obs)
        if S["lid_phase"] in ("parked",) or (S["lid_phase"] == "away" and t > 0.5):
            set_phase("return", obs)
    elif ph == "return":
        a, th0 = S["phase_start_pour"], S["phase_start_theta"]
        g = S["pour_grasp"]
        high = np.array([g[0], g[1], g[2] + LIFT_Z])
        put = np.array([g[0], g[1], g[2] + 0.0004])
        if t < 0.6:
            S["pour_grip"] = closed
            up = a.copy()
            up[2] = high[2]
            S["pour_cmd"] = glide(a, up, t, 0.6)
            S["ret_up"] = up
        elif t < 2.4:
            S["pour_grip"] = closed
            S["theta"] = th0 * (1.0 - smooth((t - 0.6) / 1.8))
            S["pour_cmd"] = glide(S["ret_up"], high, t - 0.6, 1.8)
        elif "released_t" not in S:
            S["theta"] = 0.0
            S["pour_grip"] = closed
            if t < 3.6:
                S["pour_cmd"] = glide(high, put, t - 2.4, 1.2)
            else:  # keep going down slowly in case the flask slipped up in the grip
                S["pour_cmd"] = S["pour_cmd"] + np.array([0.0, 0.0, -0.005 * dt])
            foot = obs["objects"]["flask"]["pos"][2]
            if (t > 3.6 and foot < S["flask0"][2] + 0.0012) or t > 5.5:
                S["released_t"] = t
                S["put_at"] = S["pour_cmd"].copy()
        elif t < S["released_t"] + 0.5:
            S["pour_grip"] = 0.035
            S["pour_cmd"] = S["put_at"]
        elif t < S["released_t"] + 1.4:
            S["pour_grip"] = 0.035
            S["pour_cmd"] = glide(S["put_at"], S["put_at"] + np.array([0.0, -0.10, 0.0]),
                                  t - S["released_t"] - 0.5, 0.9)
        elif t < S["released_t"] + 3.0:
            S["pour_grip"] = 0.035
            S["pour_cmd"] = S["put_at"] + np.array([0.0, -0.10, 0.0])
        else:
            print("t=%.2f done  dish=%.1f spill=%.2f seated=%s" % (
                t_abs, liq["dish_ml"], liq["spilled_ml"], obs["lid_seated"]))
            return None

    # slow correction of the lip position from the observed flask pose while it is held still
    if S["phase"] in ("search", "pour", "cut"):
        err = S["lip_pour"] - measured_lip(obs)[:2]
        if np.linalg.norm(err) < 0.02:
            S["lip_corr"] = np.clip(S.get("lip_corr", np.zeros(2)) + 0.04 * err, -0.01, 0.01)

    lid_arm(obs)
    if S["phase"] in ("prep", "lift", "approach"):
        S["theta"] = min(S["theta"], S["cap"])

    return {
        "pour": {"pos": [float(v) for v in S["pour_cmd"]],
                 "quat": [float(v) for v in tool_quat(S["theta"])],
                 "grip": float(S["pour_grip"])},
        "lid": {"pos": [float(v) for v in S["lid_cmd"]],
                "quat": [float(v) for v in S["lid_q"]],
                "grip": float(S["lid_grip"])},
    }
