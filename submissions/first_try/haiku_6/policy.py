"""Pour one agar plate: lid off with the lid hand, flask held high over the dish, tilt, pour, return.

Phase machine with rate-limited tracking of tool targets. The pour arm holds the flask at its neck
(tool point 3 cm to -Y of the flask axis, neck height H_POUR so the flask base clears the dish and the
lid hand). The lid hand grips the lid while it is still seated, lifts it 3 cm, parks it 10.5 cm to +Y
(clear of the stream), and puts it back after the flow has stopped.
"""

import math

import numpy as np

S = {}

H_POUR = 0.40          # tool height while the flask hangs over the dish (flask base at ~0.24 m)
NECK_H = 0.164         # neck centre above the flask foot
LID_LIFT = 0.03        # lid lifted 3 cm off its seat
PRE_TILT = math.radians(20.0)
POUR_TILT = math.radians(105.0)
TILT_MAX = math.radians(130.0)
TARGET_ML = 21.5       # stop once the dish holds this (fill window 15-25, coverage needs ~21)
SPILL_STOP_ML = 2.0
ABORT_OPEN_S = 3.4     # give up pouring this long after the lid came off, to keep open_time under 5 s
POS_SPEED = 0.25       # m/s, rate limit on tool targets
GRIP_SPEED = 0.2       # m/s of finger travel
TILT_RATE = 1.8        # rad/s
N_PHASES = 18


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _qy(angle):
    return np.array([math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0])


def _unit(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def _toward(cur, tgt, step):
    d = tgt - cur
    n = float(np.linalg.norm(d))
    if n <= step:
        return tgt.copy()
    return cur + d * (step / n)


def _at(arm, pos=True, tilt=False, grip=False):
    c = S["cmd"][arm]
    g = S["tgt"][arm]
    ok = True
    if pos:
        ok = ok and float(np.linalg.norm(c["pos"] - g["pos"])) < 0.002
    if tilt:
        ok = ok and abs(c["tilt"] - g["tilt"]) < 0.02
    if grip:
        ok = ok and abs(c["grip"] - g["grip"]) < 0.002
    return ok


def _enter(ph, obs, t):
    T = S["tgt"]
    fx, fy, nz = S["fx"], S["fy"], S["nz"]
    LX, LY, zg = S["LX"], S["LY"], S["zg"]
    DX, DY = S["DX"], S["DY"]
    gx = DX + 0.016 * math.sin(POUR_TILT)   # mouth centre lands over the dish centre at POUR_TILT
    if ph == 0:
        T["lid"]["pos"] = np.array([LX, LY, zg])
        T["lid"]["grip"] = 0.04
        T["pour"]["pos"] = np.array([fx, fy - 0.03, nz])
        T["pour"]["grip"] = 0.035
        T["pour"]["tilt"] = 0.0
    elif ph == 1:
        T["lid"]["grip"] = S["lid_gc"] - 0.003
        T["pour"]["grip"] = S["pour_gc"] - 0.002
    elif ph == 2:
        T["pour"]["pos"] = np.array([fx, fy - 0.03, H_POUR])
    elif ph == 3:
        T["pour"]["pos"] = np.array([gx, DY - 0.03, H_POUR])
    elif ph == 4:
        S["t_open"] = t
        T["lid"]["pos"] = np.array([LX, LY, zg + LID_LIFT])
        T["pour"]["tilt"] = PRE_TILT
    elif ph == 5:
        T["lid"]["pos"] = np.array([LX, LY + 0.105, zg + LID_LIFT])
    elif ph == 6:
        S["tilt_tgt"] = POUR_TILT
        T["pour"]["tilt"] = POUR_TILT
    elif ph == 7:
        T["pour"]["tilt"] = 0.0
    elif ph == 8:
        T["lid"]["pos"] = np.array([LX, LY, zg + LID_LIFT])
    elif ph == 9:
        T["lid"]["pos"] = np.array([LX, LY, zg])
        S["zfloor"] = zg - 0.006
    elif ph == 10:
        T["lid"]["grip"] = 0.04
    elif ph == 11:
        T["pour"]["pos"] = np.array([fx, fy - 0.03, H_POUR])
    elif ph == 12:
        T["lid"]["pos"] = np.array([LX, LY, 0.10])
    elif ph == 13:
        T["lid"]["pos"] = np.array([LX, LY + 0.25, 0.25])
    elif ph == 14:
        T["pour"]["pos"] = np.array([fx, fy - 0.03, nz])
    elif ph == 15:
        T["pour"]["grip"] = 0.035
    elif ph == 16:
        T["pour"]["pos"] = np.array([fx, fy - 0.03, nz + 0.10])
    elif ph == 17:
        T["pour"]["pos"] = np.array([fx, fy - 0.25, nz + 0.10])


def _done(ph, obs, t, el):
    liq = obs["liquid"]
    seated = bool(obs.get("lid_seated", True))
    if ph == 0:
        return _at("lid") and _at("pour") and el > 0.2
    if ph == 1:
        return _at("lid", pos=False, grip=True) and _at("pour", pos=False, grip=True) and el > 0.4
    if ph in (2, 3, 11, 14, 16, 17):
        return _at("pour")
    if ph == 4:
        return _at("lid")
    if ph == 5:
        return _at("lid")
    if ph == 6:
        t_open = S.get("t_open", t)
        if liq["dish_ml"] >= TARGET_ML or liq["spilled_ml"] >= SPILL_STOP_ML:
            return True
        if t - t_open > ABORT_OPEN_S:
            return True
        if liq["flow_ml_s"] < 0.05 and el > 1.2 and S["tilt_tgt"] < TILT_MAX:
            S["tilt_tgt"] = min(TILT_MAX, S["tilt_tgt"] + 0.01)
            S["tgt"]["pour"]["tilt"] = S["tilt_tgt"]
        return False
    if ph == 7:
        return (liq["flow_ml_s"] < 0.05 and el > 0.1) or el > 1.0
    if ph == 8:
        return _at("lid")
    if ph == 9:
        if seated and _at("lid"):
            return True
        if _at("lid") and not seated:
            # lid resting on the rim: press down slowly, never below the floor
            p = S["tgt"]["lid"]["pos"].copy()
            p[2] = max(S["zfloor"], p[2] - 0.0005)
            S["tgt"]["lid"]["pos"] = p
        return el > 2.0
    if ph == 10:
        return _at("lid", pos=False, grip=True) and _at("pour", pos=False, tilt=True) and el > 0.3
    if ph == 12:
        return _at("lid")
    if ph == 13:
        return _at("lid")
    if ph == 15:
        return _at("pour", pos=False, grip=True) and el > 0.3
    return False


def reset(info):
    S.clear()
    S["dt"] = float(info.get("control_dt_s", 0.02))
    arms = info.get("arms", {})
    S["pour_gc"] = float(arms.get("pour", {}).get("grip_at_contact_m", 0.02))
    S["lid_gc"] = float(arms.get("lid", {}).get("grip_at_contact_m", 0.012))


def _init(obs):
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    S["q_p"] = _unit(pa["tool_quat"])
    S["q_l"] = _unit(la["tool_quat"])
    S["cmd"] = {
        "pour": {"pos": np.array(pa["tool_pos"], float), "tilt": 0.0, "grip": float(pa["opening"])},
        "lid": {"pos": np.array(la["tool_pos"], float), "grip": float(la["opening"])},
    }
    S["tgt"] = {
        "pour": {"pos": S["cmd"]["pour"]["pos"].copy(), "tilt": 0.0, "grip": float(pa["opening"])},
        "lid": {"pos": S["cmd"]["lid"]["pos"].copy(), "grip": float(la["opening"])},
    }
    fl = obs["objects"]["flask"]["pos"]
    db = obs["objects"]["dish_base"]["pos"]
    ld = obs["objects"]["dish_lid"]["pos"]
    S["fx"], S["fy"] = float(fl[0]), float(fl[1])
    S["nz"] = float(fl[2]) + NECK_H
    S["DX"], S["DY"] = float(db[0]), float(db[1])
    S["LX"], S["LY"] = float(ld[0]), float(ld[1])
    S["zg"] = float(ld[2]) + 0.6 * 0.0075   # same lid grasp height as the example policy
    S["ph"] = 0
    S["ph_t0"] = float(obs["t"])
    _enter(0, obs, float(obs["t"]))


def act(obs):
    t = float(obs["t"])
    if "cmd" not in S:
        _init(obs)
    ph = S["ph"]
    if ph >= N_PHASES:
        return None
    # abort the pour if the open window is running out, whatever the phase
    if 4 <= ph <= 6 and "t_open" in S and t - S["t_open"] > ABORT_OPEN_S:
        S["ph"] = ph = 7
        S["ph_t0"] = t
        _enter(7, obs, t)
    guard = 0
    while S["ph"] < N_PHASES and guard < 20:
        guard += 1
        el = t - S["ph_t0"]
        if not _done(S["ph"], obs, t, el):
            break
        S["ph"] += 1
        S["ph_t0"] = t
        if S["ph"] < N_PHASES:
            _enter(S["ph"], obs, t)
    if S["ph"] >= N_PHASES:
        return None

    dt = S["dt"]
    cp, tp = S["cmd"]["pour"], S["tgt"]["pour"]
    cl, tl = S["cmd"]["lid"], S["tgt"]["lid"]
    cp["pos"] = _toward(cp["pos"], tp["pos"], POS_SPEED * dt)
    dtilt = tp["tilt"] - cp["tilt"]
    cp["tilt"] += max(-TILT_RATE * dt, min(TILT_RATE * dt, dtilt))
    cp["grip"] += max(-GRIP_SPEED * dt, min(GRIP_SPEED * dt, tp["grip"] - cp["grip"]))
    cl["pos"] = _toward(cl["pos"], tl["pos"], POS_SPEED * dt)
    cl["grip"] += max(-GRIP_SPEED * dt, min(GRIP_SPEED * dt, tl["grip"] - cl["grip"]))

    q_pour = _unit(_qmul(_qy(-cp["tilt"]), S["q_p"]))   # tilt about world Y through the tool point
    return {
        "pour": {"pos": [float(v) for v in cp["pos"]],
                 "quat": [float(v) for v in q_pour],
                 "grip": float(cp["grip"])},
        "lid": {"pos": [float(v) for v in cl["pos"]],
                "quat": [float(v) for v in S["q_l"]],
                "grip": float(cl["grip"])},
    }
