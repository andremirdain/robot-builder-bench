"""Pour one agar plate: lid off to the +Y side, flask tipped over the dish under
feedback on dish_ml, flask back upright, lid replaced, both grippers released.

Timeline (approx.): grasp 0-1.9 s, lid off 1.8-2.0 s, pour from ~2.9 s,
lid back and seated ~4.5 s + pour time. Open time is kept under 5 s by
sequencing, with the lid-return gated on the flask having cleared the lid path.
"""
import math
import numpy as np

S = {}

NECK_TOP = 0.018      # neck rim sits this far above the tool point, along the flask axis
NECK_R = 0.017        # neck outer radius (flask frame)
LIFT_Z = 0.25         # pivot (tool point) height while the flask is carried over the dish
X_CLEAR = 0.45        # flask pivot x when clear of the lid's path
X_LID_OK = 0.44       # pivot x at which the lid may travel back over the dish
DOSE_ML = 21.5        # stop tipping when dish holds this much, counting flow in transit
LAG_S = 0.6           # assumed lag between untilting and flow stopping
THETA_MAX = 1.75      # max tilt, rad (100 deg)
THETA_RATE = 1.5      # tipping speed, rad/s
UNTILT_RATE = 2.0     # untipping speed, rad/s
POUR_TIMEOUT = 3.5    # s
LID_SIDE_DY = 0.17    # lid is moved this far in +Y off the dish centre
POUR_LIP_LIFT = 0.022 # tool point sits this far in -Y from the flask axis (fingertip reach)
LID_LIFT = 0.03       # lid lift height
LID_SEAT_PRESS = 0.001


def reset(info):
    S.clear()
    S["lid_contact"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["pour_contact"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    S["flags"] = set()
    S["last_t"] = None
    S["ready"] = False


def _ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _unit(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qy(a):
    """Quaternion (w, x, y, z) of a rotation by angle a about world +Y."""
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


def _pour_quat(theta):
    # world-frame tip about +Y, so the flask mouth swings toward -X (the dish side)
    return _qmul(_qy(-theta), S["q0_pour"])


def _pivot_x(theta):
    # keep the -X side of the neck rim above the dish centre at every tilt
    return S["dx"] + NECK_TOP * math.sin(theta) + NECK_R * math.cos(theta)


def _pour_vec(theta):
    return np.array([_pivot_x(theta), S["ty"], LIFT_Z, theta, S["gp"]])


def _init(obs):
    S["dx"] = float(obs["objects"]["dish_base"]["pos"][0])
    S["dy"] = float(obs["objects"]["dish_base"]["pos"][1])
    lid = np.array(obs["objects"]["dish_lid"]["pos"], float)
    fl = np.array(obs["objects"]["flask"]["pos"], float)
    S["q0_pour"] = _unit(obs["arms"]["pour"]["tool_quat"])
    S["ql"] = _unit(obs["arms"]["lid"]["tool_quat"])
    zd = float(lid[2]) + 0.6 * S["skirt"]          # lid pads: as the reference example
    S["gl"] = S["lid_contact"] - 0.004              # 3 N per finger
    S["gp"] = S["pour_contact"] - 0.003             # 40 N per finger
    S["ty"] = float(fl[1]) - POUR_LIP_LIFT          # tool point, neck centre at the fingertips
    tz = float(fl[2]) + 0.162                        # level with the neck
    fx = float(fl[0])
    lx, ly = float(lid[0]), float(lid[1])
    dx, dy = S["dx"], S["dy"]
    sy = dy + LID_SIDE_DY

    ptool = obs["arms"]["pour"]["tool_pos"]
    ltool = obs["arms"]["lid"]["tool_pos"]
    S["pour"] = {"cur": np.array([ptool[0], ptool[1], ptool[2], 0.0, 0.035]), "i": 0, "t0": None,
                 "start": None, "plan": [
        ("move", 1.2, [fx, S["ty"], tz, 0.0, 0.035], None, None),
        ("move", 0.6, [fx, S["ty"], tz, 0.0, S["gp"]], None, None),
        ("move", 0.5, [X_CLEAR, S["ty"], LIFT_Z, 0.0, S["gp"]], None, None),
        ("move", 0.4, [dx + NECK_R, S["ty"], LIFT_Z, 0.0, S["gp"]], "lid_side", None),
        ("pour",),
        ("untilt", "untilted"),
        ("move", 0.3, [X_CLEAR, S["ty"], LIFT_Z, 0.0, S["gp"]], None, None),
        ("move", 0.6, [fx, S["ty"], LIFT_Z, 0.0, S["gp"]], None, None),
        ("move", 0.6, [fx, S["ty"], tz, 0.0, S["gp"]], None, None),
        ("move", 0.25, [fx, S["ty"], tz, 0.0, 0.035], None, None),
        ("move", 0.4, [fx, S["ty"] - 0.10, tz + 0.05, 0.0, 0.035], None, None),
    ]}
    S["lid"] = {"cur": np.array([ltool[0], ltool[1], ltool[2], 0.04]), "i": 0, "t0": None,
                "start": None, "plan": [
        ("move", 1.2, [lx, ly, zd, 0.04], None, None),
        ("move", 0.6, [lx, ly, zd, S["gl"]], None, None),
        ("move", 0.2, [lx, ly, zd + LID_LIFT, S["gl"]], None, None),
        ("move", 0.45, [lx, sy, zd + LID_LIFT, S["gl"]], None, "lid_side"),
        ("move", 0.45, [dx, dy, zd + LID_LIFT, S["gl"]], "pour_clear", None),
        ("move", 0.35, [dx, dy, zd - LID_SEAT_PRESS, S["gl"]], None, None),
        ("move", 0.2, [dx, dy, zd - LID_SEAT_PRESS, 0.04], None, None),
        ("move", 0.4, [dx, dy, zd + 0.12, 0.04], None, None),
    ]}
    S["ready"] = True


GATES = {
    "lid_side": lambda: "lid_side" in S["flags"],
    "pour_clear": lambda: "untilted" in S["flags"] and S["pour"]["cur"][0] >= X_LID_OK,
}


def _run(name, t, dt, obs):
    A = S[name]
    plan = A["plan"]
    while A["i"] < len(plan):
        step = plan[A["i"]]
        kind = step[0]
        if kind == "move":
            _, dur, end, gate, flag = step
            if A["t0"] is None:
                if gate is not None and not GATES[gate]():
                    break
                A["t0"] = t
                A["start"] = A["cur"].copy()
            u = (t - A["t0"]) / dur
            if u < 1.0:
                A["cur"] = A["start"] + (np.asarray(end, float) - A["start"]) * _ease(u)
                break
            A["cur"] = np.asarray(end, float).copy()
            if flag:
                S["flags"].add(flag)
            A["i"] += 1
            A["t0"] = None
            continue
        if kind == "pour":
            if A["t0"] is None:
                A["t0"] = t
            liq = obs["liquid"]
            pred = float(liq["dish_ml"]) + LAG_S * float(liq["flow_ml_s"])
            if pred >= DOSE_ML or t - A["t0"] > POUR_TIMEOUT:
                A["i"] += 1
                A["t0"] = None
                continue
            th = min(THETA_MAX, float(A["cur"][3]) + THETA_RATE * dt)
            A["cur"] = _pour_vec(th)
            break
        if kind == "untilt":
            th = max(0.0, float(A["cur"][3]) - UNTILT_RATE * dt)
            A["cur"] = _pour_vec(th)
            if th <= 0.0:
                if len(step) > 1:
                    S["flags"].add(step[1])
                A["i"] += 1
                A["t0"] = None
                continue
            break
        # unknown or finished step
        A["i"] = len(plan)
    return A["i"] >= len(plan)


def act(obs):
    t = float(obs["t"])
    if not S["ready"]:
        _init(obs)
    dt = 0.02 if S["last_t"] is None else max(0.0, t - S["last_t"])
    S["last_t"] = t
    if t > 40.0:
        return {"done": True}
    done_p = _run("pour", t, dt, obs)
    done_l = _run("lid", t, dt, obs)
    if done_p and done_l:
        return {"done": True}
    p = S["pour"]["cur"]
    l = S["lid"]["cur"]
    return {
        "pour": {"pos": [float(p[0]), float(p[1]), float(p[2])],
                 "quat": [float(c) for c in _pour_quat(float(p[3]))],
                 "grip": float(p[4])},
        "lid": {"pos": [float(l[0]), float(l[1]), float(l[2])],
                "quat": [float(c) for c in S["ql"]],
                "grip": float(l[3])},
    }
