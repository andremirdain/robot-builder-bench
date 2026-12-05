"""Pour one agar plate with two arms, as a sequence of phases.

Order of work:
  1. Both arms go to their grasps: pour arm on the flask neck, lid arm on the lid skirt.
  2. Lid arm lifts the lid 1 cm and parks it 20 cm to +Y of the dish (open clock starts).
  3. Pour arm lifts the flask (foot 8 cm up) and slides its pivot over the dish.
  4. Flask tilts about the grip point (world Y axis) until agar flows, then holds the tilt
     while the lip is kept over the dish centre, until the dish has about 22 mL.
  5. Flask tilts back to 60 deg (flow should stop), lid goes back on its seat, is released.
  6. Flask moves away in +X, stands upright, is set down at its start pose and released.

Geometry (bench frame, metres): the flask pivot is the tool point. Tilting by theta about
world Y (flask leans toward -X) moves the pouring lip to
    lip_x = pivot_x - a*sin(theta) - r*cos(theta),   a = mouth height above grip, r = 0.017.
So pivot_x(theta) = dish_x + a*sin(theta) + r*cos(theta) keeps the lip over the dish centre.
"""

import math

import numpy as np

S = {}

FILL_ML = 22.0          # 21 mL covers the floor; the fill limit is 25 mL
FLOW_ON = 0.3           # mL/s, agar leaving the flask
FLOW_OFF = 0.05         # mL/s
R_MOUTH = 0.017         # mouth radius (34 mm neck)
MOUTH_H = 0.18          # mouth height above the flask foot
G_OFF = 0.022           # pour fingertips reach 22 mm past the tool point
LID_UP = 0.010          # lid underside lifted this far off its seat
PARK_DY = 0.20          # lid parked this far to +Y of the dish centre
FLASK_LIFT = 0.08       # flask foot raised this far while it moves over the dish
TILT_RATE = 1.5         # rad/s
TILT_MAX = math.radians(105)
TILT_BACK = math.radians(60)
TILT_FLOOR = math.radians(25)


def reset(info):
    S.clear()
    try:
        S["pour_contact"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    except (KeyError, TypeError):
        S["pour_contact"] = 0.02
    try:
        S["lid_contact"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    except (KeyError, TypeError):
        S["lid_contact"] = 0.04
    try:
        S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    except (KeyError, TypeError):
        S["skirt"] = 0.0075


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _rot_y(phi):
    return np.array([math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0])


def _move(cur, tgt, v, dt):
    """Move cur toward tgt at most v*dt per call (straight line, speed limited)."""
    d = np.asarray(tgt, float) - cur
    n = np.linalg.norm(d)
    step = v * dt
    if n <= step:
        return np.asarray(tgt, float).copy()
    return cur + d * (step / n)


def _near(a, b, tol=1e-6):
    return np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)) < tol


def _init(obs):
    arms, objs = obs["arms"], obs["objects"]
    P0 = np.array(arms["pour"]["tool_pos"], float)
    L0 = np.array(arms["lid"]["tool_pos"], float)
    F = np.array(objs["flask"]["pos"], float)
    D = np.array(objs["dish_base"]["pos"], float)
    LID = np.array(objs["dish_lid"]["pos"], float)
    S["QP"] = _unit(arms["pour"]["tool_quat"])
    S["QL"] = _unit(arms["lid"]["tool_quat"])
    S["F"], S["D"] = F, D
    zn = P0[2]
    S["zn"] = zn
    S["am"] = min(max(MOUTH_H - (zn - F[2]), 0.0), 0.05)   # mouth height above the grip
    S["zlift"] = zn + FLASK_LIFT
    S["home"] = np.array([F[0], F[1] - G_OFF, zn])          # grasp pose, flask upright
    S["lift"] = np.array([F[0], F[1] - G_OFF, S["zlift"]])  # flask lifted, still at start x
    S["lgz"] = LID[2] + 0.6 * S["skirt"]                     # lid pads on the skirt
    S["lid_seat"] = np.array([LID[0], LID[1], S["lgz"]])
    S["lid_lift"] = np.array([LID[0], LID[1], S["lgz"] + LID_UP])
    S["lid_park"] = np.array([LID[0], D[1] + PARK_DY, S["lgz"] + LID_UP])
    S["LID0"] = LID
    S["gp_open"], S["gp_close"] = 0.035, S["pour_contact"] - 0.004
    S["gl_open"], S["gl_close"] = 0.04, S["lid_contact"] - 0.004
    S["pc"], S["pq"], S["pg"] = P0.copy(), S["QP"].copy(), S["gp_open"]
    S["lc"], S["lg"] = L0.copy(), S["gl_open"]
    S["th"], S["pxc"] = 0.0, 0.0
    S["ph"], S["pt0"], S["tp"] = "reach", float(obs["t"]), float(obs["t"])


def _pour_pose(th, pxc=0.0):
    D, am = S["D"], S["am"]
    px = D[0] + am * math.sin(th) + R_MOUTH * math.cos(th) + pxc
    pos = np.array([px, D[1] - G_OFF, S["zlift"]])
    return pos, _qmul(_rot_y(-th), S["QP"])


def _lip(obs):
    """Lowest point of the flask mouth rim, from the observed flask pose."""
    f = obs["objects"]["flask"]
    u = _unit(f["up"])
    p = np.array(f["pos"], float)
    z = np.array([0.0, 0.0, 1.0])
    h = z - np.dot(z, u) * u
    n = np.linalg.norm(h)
    d = -h / n if n > 1e-6 else np.zeros(3)
    return p + MOUTH_H * u + R_MOUTH * d


def act(obs):
    t = float(obs["t"])
    if "F" not in S:
        _init(obs)
    dt = min(max(t - S["tp"], 0.0), 0.1)
    S["tp"] = t
    ph, pt = S["ph"], t - S["pt0"]
    liq = obs["liquid"]
    flow, dish = float(liq["flow_ml_s"]), float(liq["dish_ml"])
    Lm = np.array(obs["arms"]["lid"]["tool_pos"], float)
    lid_now = np.array(obs["objects"]["dish_lid"]["pos"], float)
    D = S["D"]

    def go(name):
        S["ph"] = name
        S["pt0"] = t

    pour_tgt = pour_direct = pour_quat = pour_g = None
    pour_v = 0.25
    lid_tgt = None
    lid_v = 0.3
    lid_g = None

    if ph == "reach":
        pour_tgt, pour_g, pour_v = S["home"], S["gp_open"], 0.2
        lid_tgt, lid_g, lid_v = S["lid_seat"], S["gl_open"], 0.12
        if _near(S["pc"], S["home"]) and _near(S["lc"], S["lid_seat"]) and pt > 0.2:
            go("grip")

    elif ph == "grip":
        pour_tgt, pour_g = S["home"], S["gp_close"]
        lid_tgt, lid_g = S["lid_seat"], S["gl_close"]
        if pt > 0.8:
            go("lift")

    elif ph == "lift":
        pour_tgt, pour_v = S["lift"], 0.25
        lid_tgt, lid_v = S["lid_lift"], 0.1
        if _near(S["pc"], S["lift"]) and _near(S["lc"], S["lid_lift"]) and pt > 0.1:
            go("park")

    elif ph == "park":
        lid_tgt, lid_v = S["lid_park"], 0.4
        pose0, _ = _pour_pose(0.0)
        if Lm[1] >= D[1] + PARK_DY - 0.03:
            pour_tgt, pour_v = pose0, 0.35   # lid palm is clear of the flask now
        else:
            pour_tgt = S["lift"]
        if _near(S["pc"], pose0) and _near(S["lc"], S["lid_park"]) and pt > 0.2:
            S["th"] = 0.0
            go("tilt")

    elif ph == "tilt":
        lid_tgt = S["lid_park"]
        S["th"] = min(S["th"] + TILT_RATE * dt, TILT_MAX)
        pour_direct = _pour_pose(S["th"], S["pxc"])
        if (flow > FLOW_ON and pt > 0.1) or S["th"] >= TILT_MAX:
            go("hold")

    elif ph == "hold":
        lid_tgt = S["lid_park"]
        if flow > FLOW_ON:
            # keep the observed lip over the dish centre
            err = D[0] - _lip(obs)[0]
            S["pxc"] = min(max(S["pxc"] + 0.3 * err, -0.01), 0.01)
        pour_direct = _pour_pose(S["th"], S["pxc"])
        if dish >= FILL_ML or pt > 8.0:
            go("back")

    elif ph == "back":
        lid_tgt = S["lid_park"]
        if S["th"] > TILT_BACK + 1e-9:
            S["th"] = max(S["th"] - TILT_RATE * dt, TILT_BACK)
        elif flow > FLOW_OFF and S["th"] > TILT_FLOOR:
            S["th"] = max(S["th"] - 0.6 * dt, TILT_FLOOR)
        elif pt > 0.1:
            go("lid_return")
        pour_direct = _pour_pose(S["th"], S["pxc"])

    elif ph == "lid_return":
        pour_direct = _pour_pose(S["th"], S["pxc"])
        lid_tgt, lid_v = S["lid_lift"], 0.35
        if _near(S["lc"], S["lid_lift"]) and pt > 0.1:
            go("seat")

    elif ph == "seat":
        pour_direct = _pour_pose(S["th"], S["pxc"])
        err = S["LID0"][:2] - lid_now[:2]
        ready = np.linalg.norm(err) < 0.002
        xy = S["lc"][:2] + 0.2 * err
        z = S["lid_seat"][2] if ready else S["lc"][2]
        lid_tgt, lid_v = np.array([xy[0], xy[1], z]), 0.05
        seated = bool(obs.get("lid_seated", False)) and abs(lid_now[2] - S["LID0"][2]) < 0.0015
        if (seated and np.linalg.norm(err) < 0.0025) or pt > 4.0:
            go("release")

    elif ph == "release":
        lid_tgt, lid_g = S["lc"].copy(), S["gl_open"]
        if pt > 0.5:
            go("flask_away")

    elif ph == "flask_away":
        # the lid is off the dish now; move the flask out of the dish column at the same tilt
        lid_tgt = S["lc"].copy()
        pour_tgt, pour_v = S["lift"].copy(), 0.3
        pour_tgt[0] = S["F"][0]
        pour_quat = _pour_pose(S["th"], S["pxc"])[1]
        if _near(S["pc"], pour_tgt) and pt > 0.2:
            go("flask_upright")

    elif ph == "flask_upright":
        lid_tgt = S["lc"].copy()
        S["th"] = max(S["th"] - TILT_RATE * dt, 0.0)
        pour_direct = (S["lift"].copy(), _qmul(_rot_y(-S["th"]), S["QP"]))
        if S["th"] <= 0.0 and pt > 0.1:
            go("lid_up")

    elif ph == "lid_up":
        pour_direct = (S["lift"].copy(), S["QP"].copy())
        lid_tgt, lid_v = np.array([S["LID0"][0], S["LID0"][1], S["lgz"] + 0.25]), 0.25
        lid_g = S["gl_open"]
        if _near(S["lc"], lid_tgt) and pt > 0.1:
            go("flask_down")

    elif ph == "flask_down":
        lid_tgt = S["lc"].copy()
        pour_tgt, pour_v = S["home"], 0.1
        pour_quat = S["QP"].copy()
        if _near(S["pc"], S["home"]) and pt > 0.1:
            go("flask_release")

    elif ph == "flask_release":
        lid_tgt = S["lc"].copy()
        pour_tgt, pour_quat, pour_g = S["home"], S["QP"].copy(), 0.04
        if pt > 0.5:
            go("retreat")

    elif ph == "retreat":
        lid_tgt = S["lc"].copy()
        retreat = S["home"] + np.array([0.0, -0.12, 0.0])
        pour_tgt, pour_v, pour_quat, pour_g = retreat, 0.2, S["QP"].copy(), 0.04
        if _near(S["pc"], retreat) and pt > 0.1:
            go("finished")

    elif ph == "finished":
        return None

    # apply targets
    if pour_g is not None:
        S["pg"] = float(pour_g)
    if pour_direct is not None:
        S["pc"], S["pq"] = np.asarray(pour_direct[0], float), np.asarray(pour_direct[1], float)
    elif pour_tgt is not None:
        S["pc"] = _move(S["pc"], pour_tgt, pour_v, dt)
        if pour_quat is not None:
            S["pq"] = np.asarray(pour_quat, float)
    if lid_g is not None:
        S["lg"] = float(lid_g)
    if lid_tgt is not None:
        S["lc"] = _move(S["lc"], lid_tgt, lid_v, dt)

    return {
        "pour": {"pos": [float(x) for x in S["pc"]],
                 "quat": [float(x) for x in S["pq"]],
                 "grip": S["pg"]},
        "lid": {"pos": [float(x) for x in S["lc"]],
                "quat": [float(x) for x in S["QL"]],
                "grip": S["lg"]},
    }
