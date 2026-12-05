"""Pour one agar plate: pour arm carries the flask over the dish, lid arm parks the lid aside.

Order of events (times in simulated seconds, relative to the episode start):
  0.0-2.3  lid arm descends onto the seated lid and closes gently (lid still on: dish closed)
  0.0-2.3  pour arm closes on the flask neck, lifts it to CARRY_Z, slides it over the dish
  4.5-5.2  flask pre-tilted to PRE_TILT (lid still on, no flow expected)
  T_OPEN   lid lifts 1 cm and slides 20 cm in +Y (out of the flask's path), dish is open
  T_OPEN+1 flask tilts to POUR_START; if no agar flows, the tilt is raised in small steps
  stop     when the dish holds about TARGET_ML (predicted with the flow rate), or at the window end
  stop+    flask untilts, lid returns over the dish, is lowered, released, and the flask is set down
"""

import math

import numpy as np

S = {}

GRIP_H = 0.162  # grip point height above the flask foot (neck spans 144-180 mm)
CARRY_Z = 0.37  # grip point height while carrying (absolute, m); keeps flask bottom above the lid box
LID_CARRY_Z = 0.03  # lid grip point while carrying (absolute, m)
PARK_DY = 0.20  # lid parked this far in +Y from the lid centre
PRE_TILT = 45.0  # deg, flask tilt before the lid comes off
POUR_START = 92.0  # deg, first pour angle
POUR_MAX = 106.0  # deg, never tilt past this (wrist travel is about 110 deg)
TARGET_ML = 22.0  # stop pouring when the dish holds about this much
POUR_WINDOW = 3.0  # s after the lid comes off, latest pour stop
T_PRE_TILT = 4.5  # s, start of pre-tilt
T_PRE_END = 5.2  # s, end of pre-tilt
T_OPEN = 5.4  # s, lid comes off
NOFLOW_STEP_S = 0.4  # s without flow before the pour angle is raised
NOFLOW_STEP_DEG = 3.0
POUR_OFFSET_X = 0.016  # pivot sits this far in +X of the dish centre (lip lands near the centre)


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _path(t, keys):
    """Piecewise smooth interpolation between (time, value) keys; holds before and after."""
    if t <= keys[0][0]:
        return np.array(keys[0][1], dtype=float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            s = _smooth((t - t0) / max(t1 - t0, 1e-6))
            a = np.array(v0, dtype=float)
            b = np.array(v1, dtype=float)
            return a + (b - a) * s
    return np.array(keys[-1][1], dtype=float)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _qnorm(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def _qy(theta):
    return np.array([math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0])


def _tilt_quat(theta_deg):
    """Rotate the start orientation about world Y through the grip point.

    A negative angle tips the flask top towards -X (towards the dish). S["sgn"] flips the sign
    if the first pre-tilt shows the flask leaning the wrong way.
    """
    ang = math.radians(-S["sgn"] * theta_deg)
    return _qnorm(_qmul(_qy(ang), S["R0"]))


def _theta(t):
    """Commanded flask tilt (deg) at time t."""
    if S["t_stop"] is None:
        if t < T_PRE_TILT:
            return 0.0
        if t < T_PRE_END:
            return PRE_TILT * _smooth((t - T_PRE_TILT) / (T_PRE_END - T_PRE_TILT))
        if t < T_OPEN + 0.45:
            return PRE_TILT
        if t < T_OPEN + 1.0:
            s = _smooth((t - T_OPEN - 0.45) / 0.55)
            return PRE_TILT + (S["pour_ang"] - PRE_TILT) * s
        return S["pour_ang"]
    # after the stop: untilt over 0.6 s
    s = _smooth((t - S["t_stop"]) / 0.6)
    return S["ang_stop"] * (1.0 - s)


def _pour_keys(t):
    fx, fy, fz = S["fx"], S["fy_g"], S["fz"]
    ya = fy
    ga = [fx, ya, fz + GRIP_H]  # approach / grasp point at the neck
    cl = [fx, ya, CARRY_Z]  # lifted, above the bench
    ct = [S["px"], ya, CARRY_Z]  # over the dish
    keys = [
        (0.0, S["P0"]),
        (1.6, ga),
        (2.3, ga),
        (3.7, cl),
        (4.5, ct),
    ]
    if S["t_stop"] is not None:
        ts = S["t_stop"]
        keys += [
            (ts, ct),
            (ts + 0.6, ct),  # hold over the dish while the flask untilts and drips stop
            (ts + 1.4, cl),  # back to the original x, still high
            (ts + 2.2, [fx, ya, fz + GRIP_H]),  # set down on the bench
            (ts + 2.8, [fx, ya, fz + GRIP_H]),
            (ts + 3.9, [fx, ya - 0.15, fz + GRIP_H + 0.12]),  # hand moves away from the flask
        ]
    return keys


def _pour_grip_keys(t):
    keys = [(0.0, 0.035), (1.6, 0.035), (2.3, S["gp"])]
    if S["t_stop"] is not None:
        ts = S["t_stop"]
        keys += [(ts + 2.4, S["gp"]), (ts + 2.8, 0.035)]
    return keys


def _lid_keys(t):
    gl = S["gl"]
    park = [S["lx"], S["ly"] + PARK_DY, LID_CARRY_Z]
    keys = [
        (0.0, S["L0"]),
        (1.8, gl),
        (2.3, gl),
        (T_OPEN, gl),
        (T_OPEN + 0.6, park),
    ]
    if S["t_stop"] is not None:
        ts = S["t_stop"]
        keys += [
            (ts, park),
            (ts + 0.6, [S["lx"], S["ly"], LID_CARRY_Z]),
            (ts + 0.95, gl),  # lowered onto the seat
            (ts + 1.25, gl),  # gripper opens, lid stays seated
            (ts + 1.9, [S["lx"], S["ly"], 0.20]),  # hand lifts clear
        ]
    return keys


def _lid_grip_keys(t):
    keys = [(0.0, 0.04), (1.8, 0.04), (2.3, S["gcl"])]
    if S["t_stop"] is not None:
        ts = S["t_stop"]
        keys += [(ts + 0.95, S["gcl"]), (ts + 1.25, 0.04)]
    return keys


def _init(obs):
    arms = obs["arms"]
    objs = obs["objects"]
    S["R0"] = _qnorm(arms["pour"]["tool_quat"])
    S["L0"] = np.array(arms["lid"]["tool_pos"], dtype=float)
    S["P0"] = np.array(arms["pour"]["tool_pos"], dtype=float)
    S["R0L"] = _qnorm(arms["lid"]["tool_quat"])
    flask = np.array(objs["flask"]["pos"], dtype=float)
    S["fx"], S["fy"], S["fz"] = float(flask[0]), float(flask[1]), float(flask[2])
    S["fy_g"] = S["fy"] - 0.005  # fingers close along X, so aim just to the -Y side of the axis
    dish = np.array(objs["dish_base"]["pos"], dtype=float)
    S["dx"], S["dy"] = float(dish[0]), float(dish[1])
    lid = np.array(objs["dish_lid"]["pos"], dtype=float)
    S["lx"], S["ly"], lz = float(lid[0]), float(lid[1]), float(lid[2])
    S["px"] = S["dx"] + POUR_OFFSET_X
    skirt = S.get("skirt", 0.0075)
    S["gl"] = np.array([S["lx"], S["ly"], lz + 0.6 * skirt])
    S["gp"] = S.get("contact_pour", 0.017) - 0.004
    S["gcl"] = S.get("contact_lid", 0.042) - 0.003
    S["pour_ang"] = POUR_START
    S["noflow_t"] = None
    S["t_stop"] = None
    S["ang_stop"] = 0.0
    S["sgn"] = 1.0
    S["sign_checked"] = False


def reset(info):
    S.clear()
    try:
        S["contact_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    except (KeyError, TypeError):
        S["contact_pour"] = 0.017
    try:
        S["contact_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    except (KeyError, TypeError):
        S["contact_lid"] = 0.042
    try:
        S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    except (KeyError, TypeError):
        S["skirt"] = 0.0075


def act(obs):
    t = float(obs["t"])
    if "R0" not in S:
        _init(obs)
    liq = obs["liquid"]
    flow = float(liq["flow_ml_s"])
    dish_ml = float(liq["dish_ml"])
    spilled = float(liq["spilled_ml"])
    up = np.array(obs["objects"]["flask"]["up"], dtype=float)

    # Sign check: the flask should lean towards -X once pre-tilted. If it leans to +X, flip.
    if not S["sign_checked"] and t >= T_PRE_END:
        S["sign_checked"] = True
        if up[0] > 0.2:
            S["sgn"] = -1.0

    if S["t_stop"] is None:
        # Raise the pour angle in small steps while nothing flows.
        if t >= T_OPEN + 1.0:
            if flow < 0.05:
                if S["noflow_t"] is None:
                    S["noflow_t"] = t
                elif t - S["noflow_t"] > NOFLOW_STEP_S and S["pour_ang"] < POUR_MAX:
                    S["pour_ang"] = min(POUR_MAX, S["pour_ang"] + NOFLOW_STEP_DEG)
                    S["noflow_t"] = t
            else:
                S["noflow_t"] = None
        # Stop pouring when the dish is close to the target (flow keeps going for a moment).
        if t >= T_OPEN + 0.5:
            done = (
                dish_ml + 0.5 * flow >= TARGET_ML
                or dish_ml >= 23.5
                or spilled > 2.5
                or t >= T_OPEN + POUR_WINDOW
            )
            if done:
                S["ang_stop"] = float(_theta(t))
                S["t_stop"] = t

    pour_pos = _path(t, _pour_keys(t))
    pour_quat = _tilt_quat(float(_theta(t)))
    pour_grip = float(_path(t, _pour_grip_keys(t)))

    lid_pos = _path(t, _lid_keys(t))
    lid_grip = float(_path(t, _lid_grip_keys(t)))

    if S["t_stop"] is not None and t > S["t_stop"] + 4.4:
        return None

    return {
        "pour": {
            "pos": [float(v) for v in pour_pos],
            "quat": [float(v) for v in pour_quat],
            "grip": pour_grip,
        },
        "lid": {
            "pos": [float(v) for v in lid_pos],
            "quat": [float(v) for v in S["R0L"]],
            "grip": lid_grip,
        },
    }
