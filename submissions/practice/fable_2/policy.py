"""Pour one agar plate with two Panda arms.

Sequence: `pour` grips the flask by the neck, lifts it and tips it toward -X to just below the
angle where agar starts to flow, waiting beside the dish. `lid` grips the lid, lifts it and swings
it 16 cm toward +Y. The flask slides in over the dish, tips the last few degrees, pours under
feedback on the measured volume, tips back and slides out; the lid swings back and is seated.
Then the flask is stood back on the bench.
"""

import math
import numpy as np

S = {}

DIAG = False          # second (characterisation) pour cycle; never set in the final policy
LOG = False

D2R = math.pi / 180.0
FLASK_H = 0.180
NECK_R = 0.017
BASE_R = 0.0525
HAND_HALF = 0.105     # half length of the hand along the finger axis
HAND_THICK = 0.0325   # half thickness of the hand

LEAD = 0.09           # s, tool lag compensated on fast moves
LEAD_TH = 0.10        # s, tilt lag compensated
TILT_BIAS = 0.17      # deg, sag of the flask in the grip near horizontal

PRE_MARGIN = 2.5      # deg below flow onset while waiting
FLOW_TARGET = 13.0    # mL/s
FILL_TARGET = 22.6    # mL
TAU_STOP = 0.055      # s, flow that still leaves after the stop decision
POUR_DX = 0.010       # lip relative to dish centre, x
POUR_DY = -0.012      # lip relative to dish centre, y
LID_SHIFT = 0.16      # m toward +Y
LID_LIFT = 0.022
LID_TOP = 0.030


def th0(v):
    """Tilt (deg) at which agar starts to leave a flask holding v mL."""
    return 88.90 + 0.0581 * (153.7 - v)


def delta_for(flow):
    return (max(flow, 0.0) / 2.817) ** (2.0 / 3.0)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qaxis(axis, ang):
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])


def roty(v, th):
    """v rotated about bench Y by -th (rad): +Z tips toward -X."""
    c, s = math.cos(th), math.sin(th)
    return np.array([v[0] * c - v[2] * s, v[1], v[0] * s + v[2] * c])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def dsmooth(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return 6 * x * (1 - x)


def glide(a, b, t, T, lead=0.0):
    x = t / T
    return a + (b - a) * (smooth(x) + lead * dsmooth(x) / T)


def gz(th):
    """Lowest safe tool height at tilt th (rad): flask foot and hand both clear the bench."""
    zg = S.get("zg", 0.162)
    f = zg * math.cos(th) + BASE_R * math.sin(th)
    h = HAND_HALF * math.sin(th) + HAND_THICK * abs(math.cos(th))
    return max(f + 0.03, h + 0.02)


def reach_x(th):
    """How far the pour hand reaches toward -X from the tool point at tilt th (rad)."""
    return HAND_HALF * abs(math.cos(th)) + HAND_THICK * math.sin(th)


def side_x(th_deg):
    """Tool x while tipping beside the dish: the hand stays clear of the lid hand."""
    th = th_deg * D2R
    x = S["dish0"][0] + 0.05 + reach_x(th)
    b = min(1.0, th_deg / 20.0)
    return S["home_tool"][0] + (x - S["home_tool"][0]) * b


def tilt_quat(th_deg):
    return qmul(qaxis([0.0, 1.0, 0.0], -th_deg * D2R), S["pq0"])


def lip_off(th_deg):
    return roty(S["L0"], th_deg * D2R)


def setp(name, t):
    S["pp"] = name
    S["pt0"] = t
    if LOG:
        print("PPHASE", name, "t=%.2f" % t)


def setl(name, t):
    S["lp"] = name
    S["lt0"] = t
    if LOG:
        print("LPHASE", name, "t=%.2f" % t)


def reset(info):
    S.clear()
    S["lid_contact"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["pour_contact"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    S["dt"] = float(info.get("control_dt_s", 0.02))
    S["pp"] = "approach"
    S["lp"] = "descend"
    S["pt0"] = 0.0
    S["lt0"] = 0.0
    S["first"] = True
    S["cycle"] = 0
    S["open_s"] = 0.0


def act(obs):
    t = float(obs["t"])
    dt = S["dt"]
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    ob = obs["objects"]
    liq = obs["liquid"]
    flask_pos = np.array(ob["flask"]["pos"], float)
    flask_up = np.array(ob["flask"]["up"], float)
    dish = np.array(ob["dish_base"]["pos"], float)
    lid = np.array(ob["dish_lid"]["pos"], float)
    flame = np.array(ob["flame"], float)
    flow = float(liq["flow_ml_s"])
    vol = float(liq["flask_ml"])
    dish_ml = float(liq["dish_ml"])
    ptool = np.array(pa["tool_pos"], float)
    ltool = np.array(la["tool_pos"], float)
    seated = bool(obs["lid_seated"])

    if S["first"]:
        S["first"] = False
        S["pstart"] = ptool.copy()
        S["pq0"] = np.array(pa["tool_quat"], float)
        S["lstart"] = ltool.copy()
        S["lq0"] = np.array(la["tool_quat"], float)
        S["grasp"] = np.array([flask_pos[0], flask_pos[1], ptool[2]])
        S["ldown"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
        S["dish0"] = dish.copy()
        S["lid0"] = lid.copy()
        S["flask0"] = flask_pos.copy()
        S["pcmd"] = (ptool.copy(), S["pq0"].copy(), 0.035)
        S["lcmd"] = (ltool.copy(), S["lq0"].copy(), 0.04)
        S["th"] = 0.0
    if not seated:
        S["open_s"] += dt

    # where the flask really is
    tilt_act = math.acos(max(-1.0, min(1.0, flask_up[2]))) / D2R
    d = np.array([0.0, 0.0, -1.0]) + flask_up[2] * flask_up
    n = np.linalg.norm(d)
    d = d / n if n > 1e-3 else np.array([-1.0, 0.0, 0.0])
    lip_act = flask_pos + FLASK_H * flask_up + NECK_R * d
    lip_flame = math.hypot(lip_act[0] - flame[0], lip_act[1] - flame[1])

    pp = S["pp"]
    pt = t - S["pt0"]
    lp = S["lp"]
    lt = t - S["lt0"]
    dxy = S["dish0"][:2]
    pgrip = S["pour_contact"] - 0.010
    lgrip = S["lid_contact"] - 0.004
    pour_lip = np.array([dxy[0] + POUR_DX, dxy[1] + POUR_DY])
    lift_z = 0.06

    # ------------------------------------------------------------ pour arm
    if pp == "approach":
        cmd = (glide(S["pstart"], S["grasp"], pt, 1.1), S["pq0"], 0.035)
        if pt >= 1.4:
            setp("close", t)
    elif pp == "close":
        cmd = (S["grasp"], S["pq0"], pgrip)
        if pt >= 0.6:
            S["zg"] = float(ptool[2] - flask_pos[2])
            lip0 = flask_pos + FLASK_H * flask_up + np.array([-NECK_R, 0.0, 0.0])
            S["L0"] = lip0 - ptool
            S["home_tool"] = ptool.copy()
            S["th_pre"] = th0(vol) - PRE_MARGIN
            setp("lift", t)
    elif pp == "lift":
        z = glide(S["home_tool"][2], S["home_tool"][2] + lift_z, pt, 0.7)
        cmd = (np.array([S["home_tool"][0], S["home_tool"][1], z]), S["pq0"], pgrip)
        if pt >= 0.9:
            setp("pre", t)
    elif pp == "pre":
        T = 2.4
        s = smooth(pt / T)
        th = S["th_pre"] * s
        zi = S["home_tool"][2] + lift_z + (gz(S["th_pre"] * D2R) - S["home_tool"][2] - lift_z) * s
        y = S["home_tool"][1] + (pour_lip[1] - S["home_tool"][1]) * s
        pos = np.array([side_x(th), y, max(zi, gz(th * D2R))])
        S["th"] = th
        cmd = (pos, tilt_quat(th + TILT_BIAS * s), pgrip)
        if pt >= T + 0.4:
            S["side_lip"] = (pos + lip_off(th))[:2]
            setp("ready", t)
    elif pp == "ready":
        th = S["th_pre"]
        S["th"] = th
        off = lip_off(th)
        pos = np.array([S["side_lip"][0] - off[0], S["side_lip"][1] - off[1], gz(th * D2R)])
        cmd = (pos, tilt_quat(th + TILT_BIAS), pgrip)
        if lp in ("shift", "away") and ltool[1] - dxy[1] >= 0.075:
            S["th_from"] = th
            setp("slide_in", t)
    elif pp == "slide_in":
        T = 0.35
        x = pt / T
        s = smooth(x)
        th_to = th0(vol) - 1.5
        th = S["th_from"] + (th_to - S["th_from"]) * s
        S["th"] = th
        lip = S["side_lip"] + (pour_lip - S["side_lip"]) * (s + LEAD * dsmooth(x) / T)
        off = lip_off(th)
        pos = np.array([lip[0] - off[0], lip[1] - off[1], gz(th * D2R)])
        cmd = (pos, tilt_quat(th + TILT_BIAS), pgrip)
        err = math.hypot(lip_act[0] - pour_lip[0], lip_act[1] - pour_lip[1])
        if pt >= T and err < 0.004 and lip_flame < 0.0975:
            S["I"] = 0.0
            S["poured0"] = dish_ml
            S["spill0"] = float(liq["spilled_ml"])
            setp("pour", t)
    elif pp == "pour":
        lip = pour_lip.copy()
        ftarget = FLOW_TARGET
        goal_reached = dish_ml + flow * TAU_STOP >= FILL_TARGET
        if S["cycle"] == 1:   # characterisation only: where does the stream land at higher flow?
            x0, x1, v = 0.045, 0.100, 0.025
            ta = 0.6
            tb = ta + 0.4
            tc = tb + (x1 - x0) / v
            td = tc + (x1 - x0) / v
            if pt < ta:
                rel = POUR_DX
            elif pt < tb:
                rel = POUR_DX + (x0 - POUR_DX) * smooth((pt - ta) / 0.4)
            elif pt < tc:
                rel = x0 + v * (pt - tb)
            else:
                rel = x1 - v * (pt - tc)
                ftarget = 20.0
            lip = np.array([dxy[0] + rel, pour_lip[1]])
            goal_reached = pt >= td or vol < 20.0
        tgt = th0(vol) + delta_for(ftarget) + S["I"]
        rate = max(-40.0, min(40.0, (tgt - S["th"]) / dt))
        S["th"] += rate * dt
        if pt > 0.3:
            S["I"] = max(-1.5, min(1.5, S["I"] + 0.4 * (ftarget - flow) * dt))
        th = S["th"]
        off = lip_off(th)
        pos = np.array([lip[0] - off[0], lip[1] - off[1], gz(th * D2R)])
        cmd = (pos, tilt_quat(th + TILT_BIAS + LEAD_TH * rate), pgrip)
        S["lip_hold"] = lip
        if goal_reached:
            if LOG:
                print("STOP t=%.2f dish %.2f flow %.2f" % (t, dish_ml, flow))
            setp("tip_back", t)
    elif pp == "tip_back":
        floor = th0(vol) - PRE_MARGIN
        rate = max(-90.0, min(0.0, (floor - S["th"]) / dt))
        S["th"] += rate * dt
        th = S["th"]
        off = lip_off(th)
        lip = S["lip_hold"]
        pos = np.array([lip[0] - off[0], lip[1] - off[1], gz(th * D2R)])
        cmd = (pos, tilt_quat(th + TILT_BIAS + LEAD_TH * rate), pgrip)
        if flow < 0.01 and tilt_act < th0(vol) - 0.7 and pt >= 0.06:
            S["th_from"] = th
            S["lip_from"] = lip.copy()
            S["out_x0"] = float(ptool[0])
            setp("slide_out", t)
    elif pp == "slide_out":
        T = 0.35
        x = pt / T
        s = smooth(x)
        th = S["th_from"] + (S["th_pre"] - S["th_from"]) * s
        S["th"] = th
        lip = S["lip_from"] + (S["side_lip"] - S["lip_from"]) * (s + LEAD * dsmooth(x) / T)
        off = lip_off(th)
        pos = np.array([lip[0] - off[0], lip[1] - off[1], gz(th * D2R)])
        cmd = (pos, tilt_quat(th + TILT_BIAS), pgrip)
        if pt >= T + 0.3:
            if DIAG and S["cycle"] == 0:
                setp("ready2", t)
            else:
                S["th_from"] = th
                S["pos_from"] = pos.copy()
                setp("home", t)
    elif pp == "ready2":
        th = S["th_pre"]
        S["th"] = th
        off = lip_off(th)
        pos = np.array([S["side_lip"][0] - off[0], S["side_lip"][1] - off[1], gz(th * D2R)])
        cmd = (pos, tilt_quat(th + TILT_BIAS), pgrip)
        if S["cycle"] == 1:
            S["th_pre"] = th0(vol) - PRE_MARGIN
            setp("ready", t)
    elif pp == "home":
        T = 2.4
        s = smooth(pt / T)
        th = S["th_from"] * (1 - s)
        z0 = S["pos_from"][2]
        zi = z0 + (S["home_tool"][2] + lift_z - z0) * s
        y = S["pos_from"][1] + (S["home_tool"][1] - S["pos_from"][1]) * s
        pos = np.array([side_x(th), y, max(zi, gz(th * D2R))])
        S["th"] = th
        cmd = (pos, tilt_quat(th + TILT_BIAS * (1 - s)), pgrip)
        if pt >= T + 0.3:
            setp("lower", t)
    elif pp == "lower":
        z = glide(S["home_tool"][2] + lift_z, S["home_tool"][2] + 0.001, pt, 1.1)
        cmd = (np.array([S["home_tool"][0], S["home_tool"][1], z]), S["pq0"], pgrip)
        if pt >= 1.5:
            setp("release", t)
    elif pp == "release":
        cmd = (np.array([S["home_tool"][0], S["home_tool"][1], S["home_tool"][2] + 0.001]), S["pq0"], 0.035)
        if pt >= 0.6:
            setp("back_off", t)
    elif pp == "back_off":
        a = np.array([S["home_tool"][0], S["home_tool"][1], S["home_tool"][2] + 0.001])
        cmd = (glide(a, a + np.array([0.0, -0.10, 0.0]), pt, 1.0), S["pq0"], 0.035)
        if pt >= 1.2:
            setp("done", t)
    else:
        cmd = S["pcmd"]
    S["pcmd"] = cmd

    # ------------------------------------------------------------ lid arm
    down = S.get("ldown2", S["ldown"])
    up1 = down + np.array([0.0, 0.0, LID_TOP])
    away = S["ldown"] + np.array([0.0, LID_SHIFT, LID_TOP])
    if lp == "descend":
        lcmd = (glide(S["lstart"], S["ldown"], lt, 1.2), S["lq0"], 0.04)
        if lt >= 1.5:
            setl("close", t)
    elif lp == "close":
        lcmd = (S["ldown"], S["lq0"], lgrip)
        if lt >= 0.6 and S["pp"] == "ready" and t - S["pt0"] >= 0.1:
            S["lid_rel"] = lid[:2] - ltool[:2]
            setl("lift", t)
    elif lp == "lift":
        T = 0.25
        lcmd = (glide(S["ldown"], S["ldown"] + np.array([0.0, 0.0, LID_LIFT]), lt, T, LEAD), S["lq0"], lgrip)
        if lid[2] - S["lid0"][2] >= 0.016:
            S["shift_from"] = S["ldown"] + np.array([0.0, 0.0, LID_LIFT * smooth(lt / T)])
            setl("shift", t)
    elif lp == "shift":
        T = 0.40
        lcmd = (glide(S["shift_from"], away, lt, T, LEAD), S["lq0"], lgrip)
        if lt >= T:
            setl("away", t)
    elif lp == "away":
        lcmd = (away, S["lq0"], lgrip)
        if S["pp"] == "slide_out" and ptool[0] - S["out_x0"] >= 0.026:
            # put the lid back where it sat on the base, allowing for any creep in the grip
            slip = (lid[:2] - ltool[:2]) - S["lid_rel"]
            fix = -slip + (dish[:2] - S["dish0"][:2])
            fix = np.clip(fix, -0.003, 0.003)
            S["ldown2"] = S["ldown"] + np.array([fix[0], fix[1], 0.0])
            setl("unshift", t)
    elif lp == "unshift":
        T = 0.40
        lcmd = (glide(away, up1, lt, T, LEAD), S["lq0"], lgrip)
        if lt >= T and math.hypot(ltool[0] - up1[0], ltool[1] - up1[1]) < 0.004:
            setl("seat", t)
    elif lp == "seat":
        T = 0.36
        lcmd = (glide(up1, down, lt, T, 0.04), S["lq0"], lgrip)
        if lt >= T + 0.15 and (seated or lt >= 1.0):
            if DIAG and S["cycle"] == 0:
                setl("hold2", t)
            else:
                setl("open", t)
    elif lp == "hold2":
        lcmd = (down, S["lq0"], lgrip)
        if lt >= 0.8 and S["pp"] == "ready2":
            S["cycle"] = 1
            S["ldown"] = down.copy()
            S.pop("ldown2", None)
            setl("close", t)
    elif lp == "open":
        lcmd = (down, S["lq0"], 0.04)
        if lt >= 0.4:
            setl("rise", t)
    elif lp == "rise":
        lcmd = (glide(down, S["lstart"], lt, 0.9), S["lq0"], 0.04)
        if lt >= 1.1:
            setl("done", t)
    else:
        lcmd = S["lcmd"]
    S["lcmd"] = lcmd

    if LOG:
        print("L,%.2f,%s,%s,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f" % (
            t, S["pp"], S["lp"], S["th"], tilt_act, flow, vol, dish_ml,
            liq["spilled_ml"], lip_act[0] - dxy[0], lip_act[1] - dxy[1], lip_act[2],
            ptool[0], ptool[1], ptool[2], cmd[0][0], cmd[0][1], cmd[0][2],
            lid[0] - S["dish0"][0], lid[1] - S["dish0"][1], lid[2], int(seated),
            pa["opening"], la["opening"], ltool[0], ltool[1], ltool[2], lip_flame, S["open_s"]))

    if S["pp"] == "done" and S["lp"] == "done":
        return None
    return {"pour": {"pos": [float(v) for v in cmd[0]], "quat": [float(v) for v in cmd[1]], "grip": float(cmd[2])},
            "lid": {"pos": [float(v) for v in lcmd[0]], "quat": [float(v) for v in lcmd[1]], "grip": float(lcmd[2])}}
