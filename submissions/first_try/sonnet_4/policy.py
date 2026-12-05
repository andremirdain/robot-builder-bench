import math
import numpy as np

S = {}
PHI_READY = math.radians(82.0)
NECK_R = 0.017
FLASK_H = 0.18
LIP_Z = 0.16          # height of the pouring lip while pouring
STAGE_DX = 0.09       # staging lip is this far +X of the dish centre
POUR_DX = 0.01        # pouring lip is this far +X of the dish centre
LID_LIFT = 0.02
LID_SLIDE = 0.17


def ease(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x ** 3


def lerp(a, b, x):
    return a + (b - a) * x


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def roty(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def reset(info):
    S.clear()
    S["info"] = info
    S["contact_pour"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["contact_lid"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]


def lip_obs(flask):
    pos = np.array(flask["pos"], float)
    u = np.array(flask["up"], float)
    u = u / np.linalg.norm(u)
    z = np.array([0, 0, 1.0])
    d = -(z - (z @ u) * u)
    n = np.linalg.norm(d)
    d = d / n if n > 1e-3 else np.array([-1.0, 0, 0])
    return pos + FLASK_H * u + NECK_R * d


def flask_cmd(phi, lip):
    """Tool pose that tilts the flask by phi (toward -X) with its lowest rim point at lip."""
    R = roty(-phi)
    v = S["d0"] + np.array([-NECK_R, 0, FLASK_H])
    T = np.array(lip, float) - R @ v
    # clearance of flask body and hand above the bench
    low = 0.0
    u = R @ np.array([0, 0, 1.0])
    k = math.sqrt(max(0.0, 1 - u[2] ** 2))
    for s in np.linspace(0.0, FLASK_H, 19):
        rad = 0.0525 + (0.017 - 0.0525) * min(1.0, s / 0.144)
        rad = 0.0525 - (0.0525 - 0.017) * min(1.0, s / 0.144)
        c = R @ (S["d0"] + np.array([0, 0, s]))
        low = min(low, c[2] - rad * k)
    low = min(low, -(0.105 * abs(math.sin(phi)) + 0.0325 * abs(math.cos(phi))))
    zmin = 0.06 - low
    if T[2] < zmin:
        T[2] = zmin
    q = qmul(np.array([math.cos(phi / 2), 0, -math.sin(phi / 2), 0]), S["q0p"])
    return T, q


def act(obs):
    t = obs["t"]
    ap = obs["arms"]["pour"]
    al = obs["arms"]["lid"]
    obj = obs["objects"]
    liq = obs["liquid"]
    if "init" not in S:
        S["init"] = True
        S["q0p"] = np.array(ap["tool_quat"], float)
        S["p0"] = np.array(ap["tool_pos"], float)
        S["q0l"] = np.array(al["tool_quat"], float)
        S["l0"] = np.array(al["tool_pos"], float)
        fl = np.array(obj["flask"]["pos"], float)
        S["G"] = np.array([fl[0], fl[1], S["p0"][2]])
        lidp = np.array(obj["dish_lid"]["pos"], float)
        S["lidg"] = np.array([lidp[0], lidp[1], lidp[2] + 0.6 * S["skirt"]])
        dp = np.array(obj["dish_base"]["pos"], float)
        S["dish"] = dp
        S["lipstage"] = np.array([dp[0] + STAGE_DX, dp[1], LIP_Z])
        S["lippour"] = np.array([dp[0] + POUR_DX, dp[1], LIP_Z])
        S["pstate"] = "approach"
        S["lstate"] = "down"
        S["pt"] = 0.0
        S["lt"] = 0.0
        S["phi"] = 0.0
        S["pour_done"] = False
        S["lid_open"] = False
        S["lid_done"] = False
        S["pgrip"] = 0.035
        S["lgrip"] = 0.04
        S["last_t"] = t
    dt = max(1e-3, t - S["last_t"])
    S["last_t"] = t
    flow = float(liq["flow_ml_s"])
    dish_ml = float(liq["dish_ml"])
    lipo = lip_obs(obj["flask"])

    # ---------------- lid arm ----------------
    ls = S["lstate"]
    el = t - S["lt"]
    lg = S["lidg"]
    lc = S["contact_lid"] - 0.004
    if ls == "down":
        lpos = S["l0"] + (lg - S["l0"]) * ease(el / 1.2)
        S["lgrip"] = 0.04
        if el > 1.4:
            S["lstate"], S["lt"] = "close", t
    elif ls == "close":
        lpos = lg
        S["lgrip"] = lc
        if el > 0.7:
            S["lstate"], S["lt"] = "wait", t
    elif ls == "wait":
        lpos = lg
        S["lgrip"] = lc
        if S["pstate"] in ("staged", "in", "pour", "retreat"):
            S["lstate"], S["lt"] = "lift", t
    elif ls == "lift":
        S["lid_open"] = True
        lpos = lg + np.array([0, 0, LID_LIFT * ease(el / 0.3)])
        S["lgrip"] = lc
        if el > 0.3:
            S["lstate"], S["lt"] = "slide", t
    elif ls == "slide":
        lpos = lg + np.array([0, LID_SLIDE * ease(el / 0.7), LID_LIFT])
        S["lgrip"] = lc
        if el > 0.7:
            S["lstate"], S["lt"] = "hold", t
    elif ls == "hold":
        lpos = lg + np.array([0, LID_SLIDE, LID_LIFT])
        S["lgrip"] = lc
        if S["pour_done"] and lipo[0] >= S["lipstage"][0] - 0.03:
            S["lstate"], S["lt"] = "back", t
    elif ls == "back":
        lpos = lg + np.array([0, LID_SLIDE * (1 - ease(el / 0.7)), LID_LIFT])
        S["lgrip"] = lc
        if el > 0.7:
            S["lstate"], S["lt"] = "lower", t
    elif ls == "lower":
        lpos = lg + np.array([0, 0, LID_LIFT * (1 - ease(el / 0.35))])
        S["lgrip"] = lc
        if el > 0.45:
            S["lstate"], S["lt"] = "release", t
    elif ls == "release":
        lpos = lg
        S["lgrip"] = 0.04
        if el > 0.5:
            S["lstate"], S["lt"] = "up", t
    elif ls == "up":
        lpos = lg + np.array([0, 0, 0.12 * ease(el / 0.8)])
        S["lgrip"] = 0.04
        if el > 0.9:
            S["lstate"], S["lt"] = "idle", t
            S["lid_done"] = True
    else:
        lpos = lg + np.array([0, 0, 0.12])
        S["lgrip"] = 0.04

    # ---------------- pour arm ----------------
    ps = S["pstate"]
    ep = t - S["pt"]
    G = S["G"]
    pc = S["contact_pour"] - 0.003
    q0 = S["q0p"]
    ppos = S["p0"]
    pq = q0
    if ps == "approach":
        ppos = S["p0"] + (G - S["p0"]) * ease(ep / 1.3)
        S["pgrip"] = 0.035
        if ep > 1.5:
            S["pstate"], S["pt"] = "close", t
    elif ps == "close":
        ppos = G
        S["pgrip"] = pc
        if ep > 0.8:
            S["pstate"], S["pt"] = "lift", t
    elif ps == "lift":
        ppos = G + np.array([0, 0, 0.07 * ease(ep / 0.7)])
        S["pgrip"] = pc
        if ep > 0.8:
            fl = np.array(obj["flask"]["pos"], float)
            S["Tl"] = np.array(ap["tool_pos"], float)
            S["d0"] = fl - S["Tl"]
            S["lip_up"] = S["Tl"] + S["d0"] + np.array([-NECK_R, 0, FLASK_H])
            S["pstate"], S["pt"] = "stage", t
    elif ps in ("stage", "return"):
        S["pgrip"] = pc
        x = ease(ep / 3.5)
        if ps == "return":
            x = 1 - x
        phi = x * PHI_READY
        lip = S["lip_up"] + (S["lipstage"] - S["lip_up"]) * x
        if ps == "stage" and flow > 0.02:
            pass
        ppos, pq = flask_cmd(phi, lip)
        S["phi"] = phi
        if ep > 3.7:
            if ps == "stage":
                S["pstate"], S["pt"] = "staged", t
            else:
                S["pstate"], S["pt"] = "lower", t
    elif ps == "staged":
        S["pgrip"] = pc
        ppos, pq = flask_cmd(PHI_READY, S["lipstage"])
        S["phi"] = PHI_READY
        if S["lid_open"] and al["tool_pos"][1] > lg[1] + 0.12:
            S["pstate"], S["pt"] = "in", t
    elif ps in ("in", "pour"):
        S["pgrip"] = pc
        x = ease(ep / 0.55)
        lip = S["lipstage"] + (S["lippour"] - S["lipstage"]) * x
        gate = lipo[0] <= S["lippour"][0] + 0.008 and x > 0.9
        phi = S["phi"]
        if gate:
            if ps == "in":
                S["pstate"] = "pour"
            if flow < 0.3 and dish_ml < 1.0:
                deg = 12.0 if phi < math.radians(86) else 5.0
                phi += math.radians(deg) * dt
            else:
                tgt = max(3.0, 12.0 - 0.5 * max(0.0, dish_ml - 8.0))
                rate = max(-20.0, min(4.0, 0.8 * (tgt - flow)))
                phi += math.radians(rate) * dt
            phi = min(phi, math.radians(130))
            if dish_ml + 0.3 * flow >= 22.0:
                S["pstate"], S["pt"] = "retreat", t
        S["phi"] = phi
        ppos, pq = flask_cmd(phi, lip)
    elif ps == "retreat":
        S["pgrip"] = pc
        phi = S["phi"]
        phi = max(math.radians(72.0), phi - math.radians(60.0) * dt)
        S["phi"] = phi
        done_tilt = phi <= math.radians(78.0) and flow < 0.05
        if done_tilt and "rt" not in S:
            S["rt"] = t
        if "rt" in S:
            x = ease((t - S["rt"]) / 0.5)
            lip = S["lippour"] + (S["lipstage"] - S["lippour"]) * x
            if t - S["rt"] > 0.6:
                S["pour_done"] = True
        else:
            lip = S["lippour"]
        ppos, pq = flask_cmd(phi, lip)
        if S["pour_done"] and S["lid_done"]:
            S["pstate"], S["pt"] = "return", t
            S["phi"] = PHI_READY
            # return path reuses the staging interpolation from the hover pose
            S["pstate_return_lip"] = lip
    elif ps == "lower":
        S["pgrip"] = pc
        up = flask_cmd(0.0, S["lip_up"])[0]
        ppos = up + (G - up) * ease(ep / 0.8)
        pq = q0
        if ep > 1.0:
            S["pstate"], S["pt"] = "release", t
    elif ps == "release":
        ppos = G
        S["pgrip"] = 0.035
        if ep > 0.8:
            S["pstate"], S["pt"] = "leave", t
    elif ps == "leave":
        ppos = G + np.array([0, -0.12, 0]) * ease(ep / 1.2)
        S["pgrip"] = 0.035
        if ep > 1.3:
            S["pstate"], S["pt"] = "end", t
    else:
        ppos = G + np.array([0, -0.12, 0])
        S["pgrip"] = 0.035
        if S["lid_done"]:
            return None

    return {
        "pour": {"pos": [float(v) for v in ppos], "quat": [float(v) for v in pq], "grip": float(S["pgrip"])},
        "lid": {"pos": [float(v) for v in lpos], "quat": [float(v) for v in S["q0l"]], "grip": float(S["lgrip"])},
    }
