import math
import numpy as np

# Two-arm agar pour as a phase machine.
#  - pour arm grips the flask at its neck, lifts it, pre-tilts it over the dish (lid still on),
#    then the lid arm lifts the lid off while the flask tilts to pour; stops at ~20 mL,
#    untilts, the lid goes back on, the flask goes back on the bench.
# Flask tilt is a rotation about world Y through the grip point (= the hand's own z axis).
# Flask geometry (from the brief): 180 mm tall, neck rim radius 17 mm.

S = {}
DT = 0.02

TH_PRE = math.radians(40.0)
TH_CAP = math.radians(100.0)
LIP = np.array([0.36, 0.0, 0.13])  # pouring lip target, bench frame
DISH_STOP_ML = 19.0
TH_PREPOUR = math.radians(90.0)
TH_HALF = math.radians(60.0)
TH_RAMP_RATE = math.radians(6.0)  # rad per s
HOVER = np.array([0.0, 0.0, 0.03])
LID_GRASP_DZ = 0.0099  # tool z above the lid underside when gripping
RATE_TH = 2.0      # rad/s, flask tilt
RATE_PF = 0.40     # m/s, flask base
RATE_TOOL = 0.25   # m/s, tool point (tool mode)
RATE_LID = 0.5     # m/s, lid tool point
RATE_GRIP = 0.30   # m/s, finger opening


def _qmat(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mquat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return [float(v) for v in q / np.linalg.norm(q)]


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _pf_for_lip(th, lip):
    """Flask base centre that puts the pouring lip at `lip` when tilted by th (toward -X)."""
    c, s = math.cos(th), math.sin(th)
    return np.array([lip[0] + 0.017 * c + 0.18 * s, lip[1], lip[2] + 0.017 * s - 0.18 * c])


def _follow(cur, tgt, rate, dt):
    d = tgt - cur
    n = float(np.linalg.norm(d))
    step = rate * dt
    if n <= step:
        return tgt.copy()
    return cur + d * (step / n)


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def reset(info):
    S.clear()
    S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    S["contact_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["contact_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])


HOME_LID = np.array([0.34, 0.35, 0.30])
LID_SIDE = np.array([0.0, 0.16, 0.13])  # where the lid is held while the agar flows (offset from grasp point)
LIP = np.array([0.36, 0.0, 0.13])


def reset(info):
    S.clear()
    S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    S["contact_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["contact_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])


def _init(obs):
    p = obs["arms"]["pour"]
    l = obs["arms"]["lid"]
    O = obs["objects"]
    S["R0"] = _qmat(p["tool_quat"])
    S["p_tool0"] = np.array(p["tool_pos"], float)
    S["base0"] = np.array(O["flask"]["pos"], float)
    S["lid_seat"] = np.array(O["dish_lid"]["pos"], float)
    S["Rlid"] = _qmat(l["tool_quat"])
    S["lid_quat"] = _mquat(S["Rlid"])
    S["GZ"] = S["lid_seat"] + np.array([0.0, 0.0, LID_GRASP_DZ])
    S["Hl"] = S["GZ"] + LID_SIDE
    S["T_grasp"] = np.array([S["base0"][0], S["base0"][1], S["p_tool0"][2]])
    S["mode"] = "tool"
    S["ptool"] = S["p_tool0"].copy()
    S["pquat"] = _mquat(S["R0"])
    S["th"] = np.array(0.0)
    S["th_ramp"] = TH_PREPOUR
    S["pf"] = S["base0"].copy()
    S["p_loc"] = np.zeros(3)
    S["lid"] = np.array(l["tool_pos"], float)
    S["pg"] = np.array(0.04)
    S["lg"] = np.array(0.04)
    S["phase"] = 0
    S["tph"] = 0.0
    S["t_last"] = float(obs["t"])
    S["carry_pf"] = np.array([0.5, 0.0, 0.12])


def _next(phase):
    S["phase"] = phase
    S["tph"] = 0.0


def act(obs):
    t = float(obs["t"])
    if "phase" not in S:
        _init(obs)
    dt = t - S["t_last"]
    S["t_last"] = t
    if dt <= 0.0 or dt > 0.2:
        dt = DT
    S["tph"] += dt

    A = obs["arms"]
    O = obs["objects"]
    p = A["pour"]
    l = A["lid"]
    base = np.array(O["flask"]["pos"], float)
    up = np.array(O["flask"]["up"], float)
    th_obs = math.atan2(-up[0], up[2])
    tool_p = np.array(p["tool_pos"], float)
    tool_l = np.array(l["tool_pos"], float)
    flow = float(obs["liquid"]["flow_ml_s"])
    dish_ml = float(obs["liquid"]["dish_ml"])
    seated = bool(obs["lid_seated"])
    lid_pos = np.array(O["dish_lid"]["pos"], float)

    GZ = S["GZ"]
    Hl = S["Hl"]
    T_grasp = S["T_grasp"]
    closed_lid = S["contact_lid"] - 0.004
    closed_pour = S["contact_pour"] - 0.003
    ph = S["phase"]
    tph = S["tph"]
    LID_HOVER = GZ + np.array([0.0, 0.0, 0.03])
    carry = S["carry_pf"]

    lid_t = GZ
    lid_rate = RATE_LID
    lid_g = 0.04
    pour_g = 0.04
    ptool_t = T_grasp
    th_t = None
    pf_t = None

    if ph == 0:  # both arms approach
        lid_t = LID_HOVER
        if (tph > 1.5 and _dist(tool_p, T_grasp) < 0.004 and _dist(tool_l, LID_HOVER) < 0.006) or tph > 3.0:
            _next(1)
            ph = 1
    if ph == 1:  # lid descends open beside the lid; pour arm closes
        lid_t = GZ
        pour_g = closed_pour
        ptool_t = T_grasp
        if (tph > 0.3 and _dist(tool_l, GZ) < 0.003) or tph > 2.5:
            _next(2)
            ph = 2
    if ph == 2:  # close both grips
        lid_t = GZ
        lid_g = closed_lid
        pour_g = closed_pour
        ptool_t = T_grasp
        if tph > 0.8:
            S["p_loc"] = tool_p - base
            S["R0"] = _qmat(p["tool_quat"])
            S["th"] = np.array(0.0)
            S["pf"] = base.copy()
            S["mode"] = "flask"
            _next(3)
            ph = 3
    if ph == 3:  # lift the flask off the bench, upright, away from the dish
        lid_g = closed_lid
        pour_g = closed_pour
        th_t = 0.0
        pf_t = np.array([carry[0], carry[1], 0.0 + carry[2]])
        if (tph > 0.8 and base[2] > 0.10) or tph > 3.0:
            _next(4)
            ph = 4
    if ph == 4:  # lid comes off, out to the side (open starts here)
        lid_t = Hl
        lid_g = closed_lid
        pour_g = closed_pour
        th_t = 0.0
        pf_t = np.array([carry[0], carry[1], carry[2]])
        if tph > 0.3:
            _next(5)
            ph = 5
    if ph == 5:  # lid is off; tilt straight to just below the flow, lip over the dish
        lid_t = Hl
        lid_g = closed_lid
        pour_g = closed_pour
        th_t = TH_PREPOUR
        pf_t = _pf_for_lip(TH_PREPOUR, LIP)
        if (tph > 0.2 and th_obs > TH_PREPOUR - 0.04) or tph > 1.5:
            S["th_ramp"] = TH_PREPOUR
            _next(6)
            ph = 6
    if ph == 6:  # ramp the tilt until the dish has enough
        lid_t = Hl
        lid_g = closed_lid
        pour_g = closed_pour
        S["th_ramp"] = min(TH_CAP, S["th_ramp"] + TH_RAMP_RATE * dt)
        th_t = S["th_ramp"]
        pf_t = _pf_for_lip(th_t, LIP)
        if dish_ml >= DISH_STOP_ML or tph > 2.5:
            _next(7)
            ph = 7
    if ph == 7:  # untilt upright, away from the lid
        lid_t = Hl
        lid_g = closed_lid
        pour_g = closed_pour
        th_t = 0.0
        pf_t = np.array([carry[0], carry[1], carry[2]])
        if (flow < 0.01 and th_obs < math.radians(25) and tph > 0.1) or tph > 2.0:
            _next(8)
            ph = 8
    if ph == 8:  # lid back over its seat: align to ~0.1 mm above the rim, then lower slowly
        lid_g = closed_lid
        th_t = 0.0
        pf_t = np.array([carry[0], carry[1], carry[2]])
        err = S["lid_seat"][:2] - lid_pos[:2]
        e = float(np.linalg.norm(err))
        xy_target = tool_l[:2] + err
        zt = S.get("zt", GZ[2] + 0.02)
        if e > 0.0004:
            zt = GZ[2] + 0.02
        elif e < 0.00015:
            # gentle, force-bounded descent: never command more than 2 mm below where the lid is now
            zt = max(GZ[2], min(zt - 0.02 * dt, tool_l[2] - 0.002))
        S["zt"] = zt
        lid_t = np.array([xy_target[0], xy_target[1], zt])
        lid_rate = RATE_LID if zt > GZ[2] + 0.01 else 0.06
        if (seated or (lid_pos[2] < 0.0170 and e < 0.0005)) and tph > 0.3 or tph > 6.0:
            _next(9)
            ph = 9
    if ph == 9:  # release the lid (it drops the last few mm), pads open, no more pushing
        S["lid"] = tool_l.copy()
        lid_t = tool_l.copy()
        lid_g = 0.04
        th_t = 0.0
        pf_t = np.array([carry[0], carry[1], carry[2]])
        if tph > 0.5:
            _next(10)
            ph = 10
    if ph == 10:  # lid arm moves clear; flask goes down to the bench
        lid_t = HOME_LID
        lid_g = 0.04
        th_t = 0.0
        pf_t = np.array([S["base0"][0], S["base0"][1], 0.0])
        if (tph > 0.8 and base[2] < 0.004) or tph > 4.0:
            _next(11)
            ph = 11
    if ph == 11:  # release the flask
        lid_t = HOME_LID
        lid_g = 0.04
        pour_g = 0.04
        th_t = 0.0
        pf_t = np.array([S["base0"][0], S["base0"][1], 0.0])
        if tph > 0.8:
            S["ptool"] = tool_p.copy()
            S["pquat"] = _mquat(_qmat(p["tool_quat"]))
            S["mode"] = "tool"
            _next(12)
            ph = 12
    if ph == 12:  # pour arm backs off along -Y
        lid_t = HOME_LID
        lid_g = 0.04
        pour_g = 0.04
        ptool_t = S["ptool"] + np.array([0.0, -0.12, 0.05])
        if tph > 1.5:
            _next(13)
            ph = 13

    S["phase"] = ph

    # ---- followers (smooth, rate limited commands) ----
    if S["mode"] == "flask":
        if th_t is not None:
            S["th"] = _follow(S["th"], np.array(th_t), RATE_TH, dt)
        if pf_t is not None:
            S["pf"] = _follow(S["pf"], pf_t, RATE_PF, dt)
        th = float(S["th"])
        pour_pos = S["pf"] + _ry(-th) @ S["p_loc"]
        pour_quat = _mquat(_ry(-th) @ S["R0"])
    else:
        S["ptool"] = _follow(S["ptool"], ptool_t, RATE_TOOL, dt)
        pour_pos = S["ptool"]
        pour_quat = S["pquat"]

    S["lid"] = _follow(S["lid"], lid_t, lid_rate, dt)
    S["pg"] = _follow(S["pg"], np.array(pour_g), RATE_GRIP, dt)
    S["lg"] = _follow(S["lg"], np.array(lid_g), RATE_GRIP, dt)

    return {
        "pour": {"pos": [float(v) for v in pour_pos], "quat": pour_quat,
                 "grip": float(np.clip(S["pg"], 0.0, 0.04))},
        "lid": {"pos": [float(v) for v in S["lid"]], "quat": S["lid_quat"],
                "grip": float(np.clip(S["lg"], 0.0, 0.04))},
    }
