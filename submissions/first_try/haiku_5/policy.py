"""Pour one agar plate with two arms.

Sequence (pour arm = flask, lid arm = lid):
  1. pour arm moves to the flask neck and closes on it; lid arm drops onto the lid rim and closes.
  2. pour arm lifts the flask upright and carries its lip over the dish centre (lid still on).
  3. lid arm lifts the lid off the base and moves it sideways, clear of the stream (open clock starts).
  4. pour arm tilts about the grip point, keeping the lip over the dish centre, until agar flows;
     it holds the tilt until the dish reads about 21 mL, or until the open-time guard runs out.
  5. pour arm untilts; lid arm brings the lid back and seats it; lid releases.
  6. pour arm sets the flask back on the bench upright, releases, and retreats.

Geometry used (from the observation and the info dict):
  flask axis passes 0.010 m in +Y from the pour tool point; tool z (approach) is +Y, so rotating the
  pour hand about world Y tilts the flask about the grip point with the lip on the -X side.
"""

import math

import numpy as np

DT = 0.02
S = {}

LIP_X_OFF = 0.017      # neck outer radius: lip sits this far out from the axis
LIP_Z_OFF = 0.020      # rim is 0.02 m above the grip point (flask neck top at 0.18 m, grip at 0.16 m)
AXIS_Y_OFF = 0.010     # flask axis is 10 mm in +Y from the pour tool point
GRASP_UP = 0.160       # grip height above the flask underside
Z_POUR = 0.230         # tool height while carrying the upright flask over the dish
LID_LIFT_Z = 0.0376    # lid tool height while the lid is off the base
LID_SEAT_Z = 0.0076 + 0.0045   # lid tool height when seated (underside 7.6 mm above bench)
LID_SIDE_Y = 0.140     # lid is parked at this y (away from the stream at y=0)
TARGET_ML = 21.0
MAX_OPEN_POUR_S = 3.1  # latest elapsed open time at which the pour is stopped


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def qy(a):
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def reset(info):
    S.clear()
    S["cp"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["cl"] = float(info["arms"]["lid"]["grip_at_contact_m"])


def lin(dur, targets):
    """Move each named arm's commanded tool point to its target over dur seconds (smoothstep)."""
    cmd = S["cmd"]
    start = {a: cmd[a]["pos"].copy() for a in targets}
    goal = {a: np.asarray(targets[a], float) for a in targets}
    n = max(1, int(round(dur / DT)))
    for i in range(1, n + 1):
        s = smooth(i / n)
        for a in targets:
            cmd[a]["pos"] = start[a] + (goal[a] - start[a]) * s
        yield


def grip(dur, targets):
    cmd = S["cmd"]
    start = {a: cmd[a]["grip"] for a in targets}
    n = max(1, int(round(dur / DT)))
    for i in range(1, n + 1):
        s = smooth(i / n)
        for a in targets:
            cmd[a]["grip"] = start[a] + (targets[a] - start[a]) * s
        yield


def wait(dur):
    for _ in range(max(1, int(round(dur / DT)))):
        yield


def set_pour(th):
    dish = S["dish"]
    x = dish[0] + LIP_X_OFF * math.cos(th) + LIP_Z_OFF * math.sin(th)
    S["cmd"]["pour"]["pos"] = np.array([x, dish[1] - AXIS_Y_OFF, S["zp"]])
    S["cmd"]["pour"]["quat"] = qnorm(qmul(qy(-th), S["Qp"]))


def pour_tilt():
    """Tilt until agar flows, hold past onset, stop at target volume or the open-time guard."""
    th = 0.0
    onset = None
    hold = None
    while True:
        o = S["obs"]
        flow = o["liquid"]["flow_ml_s"]
        dml = o["liquid"]["dish_ml"]
        elapsed = o["t"] - S["t_open"]
        if onset is None and flow > 0.2:
            onset = th
            hold = th + 0.2
        if onset is None:
            if th >= 1.9:
                set_pour(th)
                yield
                break
            th += 1.2 * DT
        else:
            if dml >= TARGET_ML or elapsed > MAX_OPEN_POUR_S:
                break
            if th < hold:
                th += 0.5 * DT
        set_pour(th)
        yield
    return th


def align_lower(dur):
    """Lower the lid onto the base, correcting its xy so its centre sits over the base centre."""
    cmd = S["cmd"]
    z0 = cmd["lid"]["pos"][2]
    n = max(1, int(round(dur / DT)))
    for i in range(1, n + 1):
        o = S["obs"]
        base = np.asarray(o["objects"]["dish_base"]["pos"], float)[:2]
        tool = np.asarray(o["arms"]["lid"]["tool_pos"], float)[:2]
        lid = np.asarray(o["objects"]["dish_lid"]["pos"], float)[:2]
        xy = base + (tool - lid)
        z = z0 + (LID_SEAT_Z - z0) * smooth(i / n)
        cmd["lid"]["pos"] = np.array([xy[0], xy[1], z])
        yield


def script():
    o = S["obs"]
    F = np.asarray(o["objects"]["flask"]["pos"], float)
    U = np.asarray(o["objects"]["flask"]["up"], float)
    dish = np.asarray(o["objects"]["dish_base"]["pos"], float)[:2]
    lid0 = np.asarray(o["objects"]["dish_lid"]["pos"], float)
    S["dish"] = dish
    S["zp"] = Z_POUR
    S["Qp"] = qnorm(S["cmd"]["pour"]["quat"])
    grasp = F + GRASP_UP * U + np.array([0.0, -AXIS_Y_OFF, 0.0])
    S["grasp"] = grasp
    lid_grasp = np.array([lid0[0], lid0[1], lid0[2] + 0.0045])

    # 1. grasp: pour arm to the neck, lid arm down onto the lid rim
    yield from lin(2.0, {"pour": grasp, "lid": lid_grasp})
    yield from grip(0.6, {"pour": S["cp"] - 0.002, "lid": S["cl"] - 0.004})
    yield from wait(0.3)

    # 2. flask up and over the dish, upright, lid still seated
    yield from lin(2.0, {"pour": [dish[0] + LIP_X_OFF, dish[1] - AXIS_Y_OFF, Z_POUR]})

    # 3. lid off the base: open clock starts here
    S["t_open"] = S["obs"]["t"]
    cl = S["cmd"]["lid"]["pos"]
    yield from lin(0.3, {"lid": [cl[0], cl[1], LID_LIFT_Z]})
    yield from lin(0.4, {"lid": [dish[0], LID_SIDE_Y, LID_LIFT_Z]})

    # 4. pour
    th = yield from pour_tilt()

    # 5. untilt, then lid back on the base
    for _ in range(max(1, int(round(0.4 / DT)))):
        th = max(0.0, th - 2.0 * DT)
        set_pour(th)
        yield
    yield from lin(0.4, {"lid": [dish[0], dish[1], LID_LIFT_Z]})
    yield from align_lower(0.4)
    yield from grip(0.2, {"lid": 0.04})
    yield from lin(0.4, {"lid": [dish[0], LID_SIDE_Y, LID_LIFT_Z + 0.03]})

    # 6. flask back on the bench upright, released, retreat
    yield from lin(1.0, {"pour": [F[0], F[1] - AXIS_Y_OFF, Z_POUR]})
    yield from lin(0.8, {"pour": grasp})
    yield from grip(0.4, {"pour": 0.035})
    yield from lin(0.5, {"pour": grasp + np.array([0.0, -0.10, 0.0])})
    return None


def act(obs):
    S["obs"] = obs
    if "cmd" not in S:
        S["cmd"] = {
            "pour": {"pos": np.asarray(obs["arms"]["pour"]["tool_pos"], float),
                     "quat": np.asarray(obs["arms"]["pour"]["tool_quat"], float),
                     "grip": 0.035},
            "lid": {"pos": np.asarray(obs["arms"]["lid"]["tool_pos"], float),
                    "quat": np.asarray(obs["arms"]["lid"]["tool_quat"], float),
                    "grip": 0.04},
        }
        S["gen"] = script()
        S["done"] = False
    if S["done"]:
        return None
    try:
        next(S["gen"])
    except StopIteration:
        S["done"] = True
        return None
    out = {}
    for a in ("pour", "lid"):
        c = S["cmd"][a]
        out[a] = {"pos": [float(v) for v in c["pos"]],
                  "quat": [float(v) for v in qnorm(c["quat"])],
                  "grip": float(c["grip"])}
    return out
