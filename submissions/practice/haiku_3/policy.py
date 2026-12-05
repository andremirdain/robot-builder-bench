import math

import numpy as np

S = {}

H_GRIP = 0.162        # pour hand grips the neck 162 mm above the flask foot
E_LIP = 0.018         # pouring lip (180 mm) sits 18 mm above that grip point
LIP_Z_HIGH = 0.20     # lip height while tipping up (flask foot must clear the bench)
LIP_Z_LOW = 0.14      # lip height while pouring: the hand's palm must stay above the bench
DISH_TARGET_ML = 21.0
LEAD_S = 0.10         # stop when this long (at the current flow) would reach the target
FLOW_SET = 28.0      # mL/s: tip the flask to hold the agar stream near this rate
POUR_X_OFF = 0.010   # the stream drifts toward -X while it falls: aim the lip this far toward +X
FLOW_GAIN = 0.008    # rad per (mL/s) per s, flow regulation
SLOW_RAMP = 0.8      # rad/s: slow tip-up through the onset of flow
XY_GAIN = 3.0        # 1/s: closed-loop centring of the lip over the dish and of the lid over the base
RAMP_RATE = math.radians(100.0)
RAMP_MIN = math.radians(83.0)
RAMP_MAX = math.radians(112.0)
LID_LIFT = 0.015
LID_HOLD_DY = 0.17    # lid is parked this far to the +Y side of the dish centre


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


def _qslerp(a, b, t):
    a = _qnorm(a)
    b = _qnorm(b)
    d = float(np.dot(a, b))
    if d < 0.0:
        b = -b
        d = -d
    if d > 0.9995:
        return _qnorm(a + (b - a) * t)
    th = math.acos(min(1.0, d))
    s = math.sin(th)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / s


def _qy(phi):
    """Rotation about world +Y by phi (w, x, y, z)."""
    return np.array([math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0])


def _ease(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def _tilt_quat(th):
    # positive th tips the flask top toward -X (toward the dish)
    return _qmul(_qy(-th), S["q_pour"])


def _lip_z(th):
    k = min(1.0, max(0.0, (th - 1.3) / 0.3))
    return LIP_Z_HIGH + (LIP_Z_LOW - LIP_Z_HIGH) * k


def _pour_grip(th):
    """Grip point that keeps the pouring lip over the dish centre at tilt th."""
    up = np.array([-math.sin(th), 0.0, math.cos(th)])
    lip = np.array([S["dish"][0] + POUR_X_OFF, S["dish"][1], _lip_z(th)])
    return lip - E_LIP * up


def reset(info):
    S.clear()
    S["pour_c"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["lid_c"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["lid_h"] = float(info["labware"]["dish"]["lid_height_m"])


def _build(obs):
    objs = obs["objects"]
    F = np.array(objs["flask"]["pos"], dtype=float)
    D = np.array(objs["dish_base"]["pos"], dtype=float)
    LIDP = np.array(objs["dish_lid"]["pos"], dtype=float)
    S["dish"] = D
    S["dish0"] = D[:2].copy()
    S["q_pour"] = np.array(obs["arms"]["pour"]["tool_quat"], dtype=float)
    S["q_lid"] = np.array(obs["arms"]["lid"]["tool_quat"], dtype=float)

    pc = S["pour_c"] - 0.006
    lc = S["lid_c"] - 0.004   # firm squeeze: a loose lid tilts in the pads and jams on the rim

    G0 = np.array([F[0], F[1], F[2] + H_GRIP])
    Gpre = np.array([G0[0], -0.07, G0[2]])
    Gup = np.array([G0[0], G0[1], 0.27])
    Gpour = _pour_grip(0.9)
    Gdown = np.array([F[0], F[1], F[2] + H_GRIP])
    Gup2 = np.array([F[0], F[1], 0.27])

    LG = np.array([LIDP[0], LIDP[1], LIDP[2] + 0.6 * S["lid_h"]])
    Lhov = LG + np.array([0.0, 0.0, 0.10])
    Lup = LG + np.array([0.0, 0.0, LID_LIFT])
    Lhold = np.array([D[0], D[1] + LID_HOLD_DY, LG[2] + LID_LIFT])
    Lover = np.array([D[0], D[1], LG[2] + 0.02])   # above the dish centre
    Ldrop = np.array([D[0], D[1], LG[2]])          # seated height, centred on the base
    Lpark = np.array([D[0], D[1], LG[2] + 0.08])

    qp = S["q_pour"]
    ql = S["q_lid"]

    def P(pos, q, g):
        return {"pos": np.asarray(pos, float), "quat": np.asarray(q, float), "grip": float(g)}

    steps = [
        dict(name="approach", dur=0.7, pour=P(Gpre, qp, 0.035), lid=P(Lhov, ql, 0.04)),
        dict(name="descend", dur=0.6, pour=P(G0, qp, 0.035), lid=P(LG, ql, 0.04)),
        dict(name="grip", dur=0.4, pour=P(G0, qp, pc), lid=P(LG, ql, lc)),
        dict(name="lift_flask", dur=0.5, pour=P(Gup, qp, pc), lid=None),
        dict(name="lid_lift", dur=0.25, pour=None, lid=P(Lup, ql, lc)),
        dict(name="lid_slide", dur=0.4, pour=None, lid=P(Lhold, ql, lc)),
        dict(name="flask_to_pour", dur=0.6, pour=P(Gpour, _tilt_quat(0.9), pc), lid=None),
        dict(name="ramp", dur=0.0, tmax=4.0, pour=None, lid=None, ramp=True,
             until=lambda o: o["liquid"]["dish_ml"] + LEAD_S * o["liquid"]["flow_ml_s"] >= DISH_TARGET_ML),
        dict(name="untilt_a", dur=0.3, pour=P(_pour_grip(1.2), _tilt_quat(1.2), pc), lid=None),
        dict(name="untilt_b", dur=0.45, pour=P(Gup2, qp, pc), lid=None),
        dict(name="lid_return", dur=0.4, pour=None, lid=P(Lover, ql, lc)),
        dict(name="flask_down", dur=0.5, pour=P(Gdown, qp, pc), lid=None),
        dict(name="lid_align", dur=0.0, tmax=1.5, pour=None, lid=P(Lover, ql, lc),
             until=lambda o: _centred(o["objects"]["dish_lid"]["pos"], o["objects"]["dish_base"]["pos"], 0.0007)),
        dict(name="lid_drop", dur=0.3, pour=None, lid=P(Ldrop, ql, lc)),
        dict(name="release", dur=0.15, pour=P(Gdown, qp, 0.04), lid=P(Ldrop, ql, 0.04)),
        dict(name="settle", dur=0.0, tmax=1.0, pour=None, lid=P(Ldrop, ql, 0.04),
             until=lambda o: o["lid_seated"]),
        dict(name="retreat", dur=0.5, pour=P(Gdown + np.array([0.0, -0.12, 0.10]), qp, 0.04),
             lid=P(Lpark, ql, 0.04)),
    ]
    S["steps"] = steps
    S["pour_off"] = np.zeros(2)
    S["lid_off"] = np.zeros(2)
    S["i"] = 0
    S["t0"] = None
    S["cmd"] = {
        "pour": {"pos": np.array(obs["arms"]["pour"]["tool_pos"], float), "quat": qp, "grip": 0.035},
        "lid": {"pos": np.array(obs["arms"]["lid"]["tool_pos"], float), "quat": ql, "grip": 0.04},
    }


LID_XY_STEPS = ("lid_return", "lid_align", "lid_drop")


def _centred(a, b, tol):
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


def _ramp(obs, dt):
    """Tip the flask up to the onset of flow, then hold the stream near FLOW_SET."""
    th = S.get("theta", 0.9)
    flow = obs["liquid"]["flow_ml_s"]
    if flow < 1.0:
        th += (RAMP_RATE if th < 1.40 else SLOW_RAMP) * dt
    else:
        th += FLOW_GAIN * (FLOW_SET - flow) * dt
    th = min(RAMP_MAX, max(RAMP_MIN if flow >= 1.0 else 0.9, th))
    S["theta"] = th
    return th


def _xy_correct(obs, name, dt):
    """Integrate the observed lip and lid offsets from their targets (small closed-loop trims)."""
    D = np.array(obs["objects"]["dish_base"]["pos"][:2], float)  # the dish can be nudged: use where it is now
    S["dish_now"] = D
    if name == "ramp":
        f = np.array(obs["objects"]["flask"]["pos"], float)
        up = np.array(obs["objects"]["flask"]["up"], float)
        lip = f + 0.18 * up
        err = D[:2] - lip[:2]
        if np.linalg.norm(err) < 0.01:
            S["pour_off"] = np.clip(S["pour_off"] + XY_GAIN * err * dt, -0.008, 0.008)
    if name in ("lid_align", "lid_drop"):
        lidxy = np.array(obs["objects"]["dish_lid"]["pos"][:2], float)
        D = np.array(obs["objects"]["dish_base"]["pos"][:2], float)
        err = D[:2] - lidxy
        if np.linalg.norm(err) < 0.01:
            S["lid_off"] = np.clip(S["lid_off"] + XY_GAIN * err * dt, -0.008, 0.008)


def _lid_shift(obs):
    """Lid target moves with the dish as it is now, plus the centring trim."""
    now = np.array(obs["objects"]["dish_base"]["pos"][:2], float)
    return (now - S["dish0"]) + S["lid_off"]


def _out(d, off=None):
    pos = np.array(d["pos"], float)
    if off is not None:
        pos = pos + np.array([off[0], off[1], 0.0])
    return {"pos": [float(v) for v in pos],
            "quat": [float(v) for v in _qnorm(d["quat"])],
            "grip": float(d["grip"])}


def act(obs):
    t = obs["t"]
    if "steps" not in S:
        _build(obs)
    steps = S["steps"]
    dt = t - S.get("tprev", t)
    S["tprev"] = t
    while True:
        i = S["i"]
        if i >= len(steps):
            return None
        step = steps[i]
        if S["t0"] is None:
            S["t0"] = t
            S["start"] = {k: {"pos": v["pos"].copy(), "quat": v["quat"].copy(), "grip": v["grip"]}
                          for k, v in S["cmd"].items()}
            L = obs["liquid"]
            print("t=%.2f step %s dish_ml=%.2f flow=%.2f spilled=%.2f lid_seated=%s" % (
                t, step["name"], L["dish_ml"], L["flow_ml_s"], L["spilled_ml"], obs["lid_seated"]))
        el = t - S["t0"]
        if el >= step["dur"]:
            cond = step.get("until")
            if cond is None or cond(obs) or el >= step.get("tmax", 0.0):
                S["i"] += 1
                S["t0"] = None
                continue
        break

    _xy_correct(obs, step["name"], dt)

    if step.get("ramp"):
        th = _ramp(obs, dt)
        S["cmd"]["pour"] = {"pos": _pour_grip(th), "quat": _tilt_quat(th), "grip": S["pour_c"] - 0.006}
        return {"pour": _out(S["cmd"]["pour"], S["pour_off"]), "lid": _out(S["cmd"]["lid"], S["lid_off"])}

    x = el / step["dur"] if step["dur"] > 0 else 1.0
    e = _ease(x)
    out = {}
    for arm in ("pour", "lid"):
        tgt = step.get(arm)
        st = S["start"][arm]
        if tgt is None:
            cur = {"pos": st["pos"], "quat": st["quat"], "grip": st["grip"]}
        else:
            cur = {
                "pos": st["pos"] + (tgt["pos"] - st["pos"]) * e,
                "quat": _qslerp(st["quat"], tgt["quat"], e),
                "grip": st["grip"] + (tgt["grip"] - st["grip"]) * e,
            }
        S["cmd"][arm] = cur
        out[arm] = _out(cur, _lid_shift(obs) if (arm == "lid" and step["name"] in LID_XY_STEPS)
                        else (S["pour_off"] if (arm == "pour" and step["name"] == "ramp") else None))
    return out
