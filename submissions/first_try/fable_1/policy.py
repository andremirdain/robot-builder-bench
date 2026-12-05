"""Pour one agar plate with two Panda arms (first-try track).

Plan (all tool-pose commands, every critical step gated on what the observation shows):

  1. lid arm parks 20 cm to the +Y side; pour arm closes on the flask neck, lifts it and carries it
     upright to the pouring spot above the (still closed) dish.
  2. the flask is tipped towards -X in place, fast where no flow is physically possible and very
     slowly near the predicted spill angle, until the first agar is seen leaving (flow_ml_s > 0).
     That measures the spill angle on this flask, this fill, this simulator.  The flask is tipped
     back at once (a fraction of a mL is lost) and parked 5.5 cm further +X, just below that angle.
  3. lid arm comes back, takes the lid, lifts it 22 mm and carries it 13.5 cm to +Y; the flask
     slides in, is tipped to the measured angle and the flow is regulated on flow_ml_s / flask_ml
     until ~22.7 mL is in (or on its way to) the dish; tip back, flask out, lid back and seated.
  4. lid released, lid arm away; flask carried home, stood on the bench, released.
"""

import math

import numpy as np

S = {}

DT = 0.02

# ------------------------------------------------------------------ geometry / plan constants
Z_CARRY = 0.235          # tool height for carrying / first tipping of the flask
Z_POUR = 0.135           # tool (neck) height while pouring
LIP_DX = 0.014           # pouring lip this far +X of the dish centre (a thrown stream lands further -X)
LIP_DY = -0.010          # pouring lip, -Y of the dish centre (room for the lid hand on +Y)
LIP_FLAME_MAX = 0.091    # lip to flame when set at 84 deg (rule: 0.10; the lip moves ~3 mm out when tipped further)
LIP_FLAME_OK = 0.098     # no agar may leave the flask unless the lip is at least this close to the flame
STAGE_BELOW = 1.2        # while the flask travels it is kept this many degrees below the spill angle
STAGE_DX = 0.060         # flask waits this far +X of the pouring spot while the lid hand is over the dish
LID_AWAY = 0.135         # lid is carried this far to +Y
LID_LIFT = 0.022         # lid is lifted this much before it travels sideways
LID_CLEAR = 0.014        # above this height over the seat the lid fingers are clear of the base rim
PARK_DY = 0.20           # lid arm parking offset (+Y)
TARGET_ML = 22.7         # wanted in the dish (window 15..25, full coverage needs ~21)
MAX_OPEN_S = 5.0
CUT_STEP = 6.0           # the hand is stepped back by the over-tilt plus this (deg) to stop the pour
THETA_MAX = 104.0        # deg: the hand is never turned further (its last joint has about 110 deg of travel)
F_MAX = 28.0             # mL/s: hardest pour used when the clock is short
F_MIN = 22.0             # mL/s: gentlest pour, used when the clock allows (a hard stream may be thrown far)


# ------------------------------------------------------------------ small maths
def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _smooth(x):
    x = _clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _dsmooth(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return 6.0 * x * (1.0 - x)


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def _tilt_quat(theta_deg):
    """Hand orientation for a flask tipped by theta towards -X (rotation about -Y, the hand's own axis)."""
    h = 0.5 * math.radians(theta_deg)
    q = _qmul(np.array([math.cos(h), 0.0, -math.sin(h), 0.0]), S["pour_q0"])
    n = float(np.linalg.norm(q))
    return q / n if n > 0 else q


class Move:
    """Straight point-to-point move with smooth start and stop."""

    def __init__(self, p0, p1, t0, dur):
        self.p0 = np.array(p0, dtype=float)
        self.p1 = np.array(p1, dtype=float)
        self.t0 = float(t0)
        self.dur = max(float(dur), 1e-3)

    def at(self, t):
        x = (t - self.t0) / self.dur
        pos = self.p0 + (self.p1 - self.p0) * _smooth(x)
        vel = (self.p1 - self.p0) * (_dsmooth(x) / self.dur)
        return pos, vel

    def done(self, t, extra=0.0):
        return t >= self.t0 + self.dur + extra


def _capacity_ml(theta_deg, rb, rn, h_cone, h_tot, n=240):
    """Volume the tipped flask can hold below its lowest rim point (cone + neck, numerical)."""
    th = math.radians(theta_deg)
    uz = math.cos(th)
    dz = -math.sin(th)
    z_lip = h_tot * uz + rn * dz
    s = (np.arange(n) + 0.5) * (h_tot / n)
    r = np.where(s < h_cone, rb + (rn - rb) * (s / h_cone), rn)
    if abs(dz) < 1e-9:
        area = np.where(s * uz < z_lip, math.pi * r * r, 0.0)
    else:
        a0 = (s * uz - z_lip) / (-dz)
        a = np.clip(a0 / r, -1.0, 1.0)
        area = r * r * (np.arccos(a) - a * np.sqrt(1.0 - a * a))
    return float(np.sum(area) * (h_tot / n) * 1e6)


# ------------------------------------------------------------------ reset
def reset(info):
    S.clear()
    S["phase"] = "init"
    S["contact_lid"] = 0.0338
    S["contact_pour"] = 0.0096
    S["skirt"] = 0.0075
    S["flask_h"] = 0.18
    S["neck_r_in"] = 0.0152
    S["neck_r_out"] = 0.017
    S["neck_start"] = 0.144
    S["base_r"] = 0.0525
    S["dish_r_in"] = 0.0426
    S["v0_info"] = 150.0
    S["flame_r"] = 0.10
    S["max_open"] = MAX_OPEN_S
    S["max_spill"] = 3.0
    try:
        for k, v in info["numbers"].items():
            if "spill" in str(k).lower() and isinstance(v, (int, float)) and 0.5 <= float(v) <= 20.0:
                S["max_spill"] = float(v)
    except Exception:
        pass
    try:
        S["contact_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
        S["contact_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])
        dish = info["labware"]["dish"]
        fl = info["labware"]["flask"]
        S["skirt"] = float(dish["lid_height_m"])
        S["dish_r_in"] = float(dish["inner_radius_m"])
        S["flask_h"] = float(fl["height_m"])
        S["neck_r_in"] = float(fl["neck_inner_radius_m"])
        S["neck_r_out"] = float(fl["neck_outer_radius_m"])
        S["neck_start"] = float(fl["neck_starts_at_z_m"])
        S["base_r"] = float(fl["base_radius_m"])
        S["v0_info"] = float(fl["agar_ml_at_start"])
        S["flame_r"] = float(info["numbers"]["flame_radius_m"])
        S["max_open"] = float(info["numbers"]["max_open_s"])
    except Exception:
        pass
    # predicted spill angle and how fast the capacity falls with tilt (mL per degree) from the geometry
    S["th_geo"] = 88.8
    S["c_est"] = 19.0
    try:
        wall = max(0.0, S["neck_r_out"] - S["neck_r_in"])
        rb = S["base_r"] - wall
        grid = np.arange(60.0, 110.01, 0.25)
        caps = np.array([_capacity_ml(g, rb, S["neck_r_in"], S["neck_start"], S["flask_h"]) for g in grid])
        v0 = S["v0_info"]
        idx = int(np.argmax(caps < v0))
        if 0 < idx < len(grid):
            g0, g1 = grid[idx - 1], grid[idx]
            c0, c1 = caps[idx - 1], caps[idx]
            th = g0 + (c0 - v0) / max(c0 - c1, 1e-6) * (g1 - g0)
            slope = (c0 - c1) / (g1 - g0)
            if 75.0 < th < 100.0:
                S["th_geo"] = float(th)
            if 4.0 < slope < 40.0:
                S["c_est"] = float(slope)
    except Exception:
        pass


# ------------------------------------------------------------------ observation helpers
def _vec(x):
    return np.array(x, dtype=float).reshape(-1)


def _read(obs):
    o = {}
    o["t"] = float(obs["t"])
    o["pt"] = _vec(obs["arms"]["pour"]["tool_pos"])
    o["lt"] = _vec(obs["arms"]["lid"]["tool_pos"])
    o["p_open"] = float(obs["arms"]["pour"]["opening"])
    o["l_open"] = float(obs["arms"]["lid"]["opening"])
    ob = obs["objects"]
    o["base"] = _vec(ob["dish_base"]["pos"])
    o["lid"] = _vec(ob["dish_lid"]["pos"])
    o["lid_up"] = _vec(ob["dish_lid"]["up"])
    o["flask"] = _vec(ob["flask"]["pos"])
    o["fup"] = _vec(ob["flask"]["up"])
    fl = ob["flame"]
    o["flame"] = _vec(fl["pos"] if isinstance(fl, dict) else fl)
    lq = obs["liquid"]
    o["dish_ml"] = float(lq["dish_ml"])
    o["flask_ml"] = float(lq["flask_ml"])
    o["spilled"] = float(lq["spilled_ml"])
    o["flow"] = float(lq["flow_ml_s"])
    o["seated"] = bool(obs["lid_seated"])
    up = o["fup"]
    o["tilt"] = math.degrees(math.atan2(math.hypot(up[0], up[1]), up[2]))
    o["tilt_signed"] = math.degrees(math.atan2(-up[0], up[2]))
    # pouring lip: lowest point of the (inner) rim
    c = o["flask"] + S["flask_h"] * up
    d = np.array([0.0, 0.0, -1.0]) + up[2] * up
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-6 else np.array([-1.0, 0.0, 0.0])
    o["lip"] = c + S["neck_r_in"] * d
    return o


def _first(o):
    """Everything that is fixed once the scene has been seen."""
    S["pour_q0"] = _vec(S["obs0"]["arms"]["pour"]["tool_quat"])
    S["lid_q0"] = _vec(S["obs0"]["arms"]["lid"]["tool_quat"])
    S["pour_home"] = o["pt"].copy()
    S["lid_home"] = o["lt"].copy()
    S["dish_xy"] = o["base"][:2].copy()
    S["lid_seat_z"] = float(o["lid"][2])
    S["flask_home"] = o["flask"].copy()
    S["flame_xy"] = o["flame"][:2].copy()
    S["v0"] = o["flask_ml"]
    # where the pouring lip should be
    lip = S["dish_xy"] + np.array([LIP_DX, LIP_DY])
    dy = lip[1] - S["flame_xy"][1]
    lim = min(LIP_FLAME_MAX, S["flame_r"] - 0.007)
    xmax = S["flame_xy"][0] + math.sqrt(max(lim * lim - dy * dy, 1e-6))
    lip[0] = min(lip[0], xmax)
    lip[0] = max(lip[0], S["dish_xy"][0] - 0.005)
    S["lip_des"] = lip
    # tool point for that lip at ~89 deg (corrected later from the observed flask pose)
    grip_s = float(o["pt"][2] - o["flask"][2])            # tool height above the flask's foot
    S["grip_s"] = grip_s
    S["g_pour"] = np.array([lip[0] + (S["flask_h"] - grip_s) + 0.0004, lip[1], Z_POUR])
    # commands
    S["p_pos"] = o["pt"].copy()
    S["p_theta"] = 0.0
    S["p_grip"] = 0.035
    S["l_pos"] = o["lt"].copy()
    S["l_grip"] = 0.04
    S["p_move"] = None
    S["l_move"] = None
    S["p_lead"] = False
    S["l_lead"] = False
    S["tau_p"] = 0.0
    S["tau_l"] = 0.0
    S["lid_park"] = S["lid_home"] + np.array([0.0, PARK_DY, 0.0])
    S["t_cut_latest"] = 3.25
    S["log"] = {}


def _set_phase(name, t):
    S["phase"] = name
    S["t_phase"] = t
    S["sub"] = 0
    S["t_sub"] = t


def _set_sub(k, t):
    S["sub"] = k
    S["t_sub"] = t


def _p_go(target, t, dur, lead=False):
    S["p_move"] = Move(S["p_des"], target, t, dur)
    S["p_lead"] = lead


def _l_go(target, t, dur, lead=False):
    S["l_move"] = Move(S["l_des"], target, t, dur)
    S["l_lead"] = lead


def _servo_tilt(o, target, rate=12.0, gain=0.12):
    """Turn the hand so that the observed flask tilt goes to `target` (deg)."""
    step = _clamp(gain * (target - o["tilt"]), -rate * DT, rate * DT)
    S["p_theta"] += step


def _scan_rate(tilt):
    g = S["th_geo"]
    if tilt < 55.0:
        return 35.0
    if tilt < 70.0:
        return 12.0
    if tilt < g - 8.5:
        return 10.0
    if tilt < g - 3.2:
        return 4.0
    if tilt < g - 1.7:
        return 1.5
    if tilt < g - 0.9:
        return 0.7
    if tilt < g + 2.0:
        return 0.25
    if tilt < g + 4.0:
        return 0.5
    if tilt < g + 7.0:
        return 1.0
    return 2.0


# ------------------------------------------------------------------ main entry
def act(obs):
    try:
        return _act(obs)
    except Exception as exc:  # never crash the episode: hold the last command
        S["error"] = repr(exc)
        if "last_action" in S:
            return S["last_action"]
        return {"pour": {"pos": list(map(float, obs["arms"]["pour"]["tool_pos"])),
                         "quat": list(map(float, obs["arms"]["pour"]["tool_quat"])), "grip": 0.035},
                "lid": {"pos": list(map(float, obs["arms"]["lid"]["tool_pos"])),
                        "quat": list(map(float, obs["arms"]["lid"]["tool_quat"])), "grip": 0.04}}


def _act(obs):
    if "phase" not in S:
        reset({})
    if S["phase"] == "init":
        S["obs0"] = obs
    o = _read(obs)
    t = o["t"]
    if S["phase"] == "init":
        _first(o)
        S["p_des"] = S["p_pos"].copy()
        S["l_des"] = S["l_pos"].copy()
        _set_phase("start", t)
    if S["phase"] == "done":
        return None

    # ---- bookkeeping that runs in every phase
    if "t_open0" in S and "t_closed" not in S:
        pass
    if S.get("opened") and not o["seated"] and "t_open0" not in S:
        S["t_open0"] = t
    S["o"] = o

    handler = _PHASES[S["phase"]]
    handler(o, t)
    if S["phase"] == "done":
        return None

    # ---- turn the desired poses into commands
    p_vel = np.zeros(3)
    if S["p_move"] is not None:
        S["p_des"], p_vel = S["p_move"].at(t)
    l_vel = np.zeros(3)
    if S["l_move"] is not None:
        S["l_des"], l_vel = S["l_move"].at(t)
    p_cmd = S["p_des"] + (S["tau_p"] * p_vel if S["p_lead"] else 0.0)
    l_cmd = S["l_des"] + S.get("l_corr", np.zeros(3)) + (S["tau_l"] * l_vel if S["l_lead"] else 0.0)
    if "l_z" in S:
        l_cmd = l_cmd.copy()
        l_cmd[2] = S["l_z"]
    S["p_pos"], S["l_pos"] = p_cmd, l_cmd
    action = {"pour": {"pos": [float(v) for v in p_cmd],
                       "quat": [float(v) for v in _tilt_quat(S["p_theta"])],
                       "grip": float(S["p_grip"])},
              "lid": {"pos": [float(v) for v in l_cmd],
                      "quat": [float(v) for v in S["lid_q0"]],
                      "grip": float(S["l_grip"])}}
    S["last_action"] = action
    return action


# ------------------------------------------------------------------ phases
def _ph_start(o, t):
    """Lid arm parks, pour arm reaches the flask neck.  Both moves also measure how far the tool lags."""
    if S["sub"] == 0:
        _l_go(S["lid_park"], t, 0.9)
        target = np.array([o["flask"][0], o["flask"][1], S["pour_home"][2]])
        S["neck_target"] = target
        _p_go(target, t, 1.0)
        S["lag_p"] = 0.0
        S["lag_l"] = 0.0
        _set_sub(1, t)
        return
    # integral of (commanded - observed) along the travel = lag * distance
    S["lag_p"] += (S["p_des"][1] - o["pt"][1]) * DT
    S["lag_l"] += (S["l_des"][1] - o["lt"][1]) * DT
    if t - S["t_sub"] >= 1.45:
        dp = abs(S["neck_target"][1] - S["pour_home"][1])
        tp = S["lag_p"] / dp if dp > 0.02 else 0.0
        tl = S["lag_l"] / PARK_DY
        S["log"]["lag_p"] = tp
        S["log"]["lag_l"] = tl
        S["tau_p"] = _clamp(0.85 * tp, 0.0, 0.14)
        S["tau_l"] = _clamp(0.85 * tl, 0.0, 0.14)
        _set_phase("grasp", t)


def _ph_grasp(o, t):
    if S["sub"] == 0:
        # last small correction onto the neck axis, then close
        target = np.array([o["flask"][0], o["flask"][1], S["p_des"][2]])
        _p_go(target, t, 0.2)
        _set_sub(1, t)
    elif S["sub"] == 1:
        if t - S["t_sub"] >= 0.35:
            S["p_grip"] = 0.0
            _set_sub(2, t)
    elif S["sub"] == 2:
        if t - S["t_sub"] >= 0.7:
            S["grip_off"] = o["pt"] - o["flask"]
            _set_phase("lift", t)


def _ph_lift(o, t):
    if S["sub"] == 0:
        target = S["p_des"].copy()
        target[2] = Z_CARRY
        _p_go(target, t, 0.9)
        _set_sub(1, t)
    elif S["p_move"].done(t, 0.15):
        if o["flask"][2] < S["flask_home"][2] + 0.03 and not S.get("regrasped"):
            # the flask stayed behind: open, go back down and take it again (once)
            S["regrasped"] = True
            S["p_grip"] = 0.035
            _set_phase("regrasp", t)
            return
        _set_phase("carry", t)


def _ph_regrasp(o, t):
    if S["sub"] == 0:
        if t - S["t_sub"] >= 0.5:
            target = np.array([o["flask"][0], o["flask"][1], o["flask"][2] + S["grip_s"]])
            _p_go(target, t, 1.0)
            _set_sub(1, t)
    elif S["sub"] == 1:
        if S["p_move"].done(t, 0.4):
            S["p_grip"] = 0.0
            _set_sub(2, t)
    elif S["sub"] == 2:
        if t - S["t_sub"] >= 0.8:
            _set_phase("lift", t)


def _ph_carry(o, t):
    if S["sub"] == 0:
        target = np.array([S["g_pour"][0], S["g_pour"][1], Z_CARRY])
        _p_go(target, t, 1.6)
        _set_sub(1, t)
    elif S["p_move"].done(t, 0.2):
        S["scan_low"] = False
        S["lip_fixed"] = False
        S["cal_v0"] = o["flask_ml"]
        _set_phase("scan", t)


def _flow_seen(o, v_ref):
    return o["flow"] > 1e-6 or o["flask_ml"] < v_ref - 0.02


def _ph_scan(o, t):
    """Tip the flask in place over the closed dish until the first agar leaves: measures the spill angle."""
    tilt = o["tilt"]
    if _flow_seen(o, S["cal_v0"]):
        S["th"] = tilt
        S["cal_flow"] = o["flow"]
        S["cal_theta_cmd"] = S["p_theta"]
        S["cal_rate"] = S.get("scan_w", 0.0)
        S["p_theta"] -= 2.0
        S["t_cal"] = t
        _set_phase("cal_back", t)
        return
    moving = S["p_move"] is not None and not S["p_move"].done(t, 0.25)
    if S["sub"] == 0:
        # high: tip to 70 deg, then come down to pouring height
        if tilt >= 70.0:
            target = np.array([S["g_pour"][0], S["g_pour"][1], Z_POUR])
            _p_go(target, t, 0.9)
            _set_sub(1, t)
            return
        w = _scan_rate(tilt)
    elif S["sub"] == 1:
        # lowering: keep tipping gently, but not beyond 80 deg
        w = min(_scan_rate(tilt), 6.0) if tilt < 80.0 else 0.0
        if not moving:
            _set_sub(2, t)
    elif S["sub"] == 2:
        w = _scan_rate(tilt)
        if tilt >= 84.0 and not S["lip_fixed"]:
            # put the real lip (from the observed flask pose) where it should be
            S["lip_fixed"] = True
            d = S["lip_des"] - o["lip"][:2]
            n = float(np.linalg.norm(d))
            if n > 0.0008:
                if n > 0.02:
                    d = d * (0.02 / n)
                S["g_pour"][:2] = S["p_des"][:2] + d
                _p_go(np.array([S["g_pour"][0], S["g_pour"][1], Z_POUR]), t, 0.4)
                _set_sub(3, t)
                return
    else:
        w = 0.0
        if not moving:
            _set_sub(2, t)
    if S["p_theta"] >= THETA_MAX:
        w = 0.0
        if t - S["t_sub"] > 3.0:
            S["abort"] = True
            _set_phase("p_raise", t)
            return
    S["scan_w"] = w
    S["p_theta"] += w * DT


def _ph_cal_back(o, t):
    """Agar was seen: tip back just below the spill angle and wait for the flow to stop.

    The hand was stepped back by 2 deg; how fast the observed tilt follows tells how quickly a pour
    can be cut off later (tau_rot = time to complete 63 % of the step).
    """
    drop = S["th"] - o["tilt"]
    prev_t, prev_d = S.get("cb_prev", (S["t_cal"], 0.0))
    for key, level in (("t_dead", 0.10), ("t_63", 1.26)):
        if key not in S and drop >= level:
            frac = (level - prev_d) / max(drop - prev_d, 1e-6)
            S[key] = prev_t + frac * (t - prev_t) - S["t_cal"]
    S["cb_prev"] = (t, drop)
    below = S.get("stage_below", STAGE_BELOW)
    el = t - S["t_phase"]
    if el >= 0.30 and o["flow"] > 1e-6 and (drop >= 0.3 or el > 0.6) and drop < 15.0:
        # the flask is back under the angle at which it started and agar still runs: keep tipping back
        # until it stops, and from now on wait that much further down
        S["p_theta"] -= 10.0 * DT
        S["stage_below"] = max(below, drop + 1.0)
    elif el >= 0.35:
        _servo_tilt(o, S["th"] - below)
    settled = abs(o["tilt"] - (S["th"] - below)) < 0.25 and o["flow"] <= 1e-6
    if (t - S["t_phase"] >= 0.7 and settled) or t - S["t_phase"] > 5.0:
        S["t_dead"] = _clamp(S.get("t_dead", 0.04), 0.0, 0.20)
        S["tau_rot"] = _clamp(S.get("t_63", 0.14) - S["t_dead"], 0.02, 0.30)
        S["log"]["th"] = S["th"]
        S["log"]["t_dead"] = S["t_dead"]
        S["log"]["tau_rot"] = S["tau_rot"]
        S["log"]["cal_lost"] = S["cal_v0"] - o["flask_ml"]
        S["log"]["cal_flow"] = S.get("cal_flow", 0.0)
        S["g_pour"] = S["p_des"].copy()
        S["g_stage"] = S["g_pour"] + np.array([STAGE_DX, 0.0, 0.0])
        _set_phase("stage", t)


def _th_back():
    """Tilt at which the flask is held after the pour: clearly below the spill angle."""
    return S["th"] - max(4.0, S.get("stage_below", 0.0) + 2.5)


def _hold_tilt_staged(o):
    _servo_tilt(o, S["th"] - S.get("stage_below", STAGE_BELOW))
    S["cmd_off0"] = S["p_theta"] - o["tilt"]      # hand command minus observed flask tilt, at rest


def _lip_dist(o):
    return float(np.linalg.norm(o["lip"][:2] - S["flame_xy"]))


def _ph_stage(o, t):
    """Flask out to its waiting place (same move as the retreat after the pour: time it)."""
    _hold_tilt_staged(o)
    if S["sub"] == 0:
        _p_go(S["g_stage"], t, 0.34, lead=True)
        _set_sub(1, t)
    elif S["sub"] == 1:
        if "t_retreat_meas" not in S and o["pt"][0] >= S["g_pour"][0] + 0.030:
            S["t_retreat_meas"] = t - S["t_sub"]
        if S["p_move"].done(t, 0.35):
            S["log"]["retreat_s"] = S.get("t_retreat_meas", -1.0)
            _set_phase("lid_fetch", t)


def _ph_lid_fetch(o, t):
    """Lid arm back over the dish (last 13.5 cm exactly as the return of the lid will be: time it), down, grip."""
    _hold_tilt_staged(o)
    lid = o["lid"]
    if S["sub"] == 0:
        S["lid_over"] = np.array([lid[0], lid[1], S["lid_home"][2]])
        _l_go(S["lid_over"] + np.array([0.0, LID_AWAY, 0.0]), t, 0.6)
        _set_sub(1, t)
    elif S["sub"] == 1:
        if S["l_move"].done(t, 0.4):
            _l_go(S["lid_over"], t, 0.5, lead=True)
            _set_sub(2, t)
    elif S["sub"] == 2:
        err = abs(o["lt"][1] - S["lid_over"][1])
        if "t_lat_meas" not in S and err < 0.001:
            S["t_lat_meas"] = t - S["t_sub"]
        if S["l_move"].done(t, 0.5):
            lat = S.get("t_lat_meas", 1.0)
            S["log"]["lid_lateral_s"] = lat
            # latest moment (after opening) at which the pour must be cut for the lid to be back in time
            back = 0.12 + S.get("t_retreat_meas", 0.25) * 0.5 + lat + 0.40
            S["t_cut_latest"] = _clamp(S["max_open"] - 0.45 - back, 2.3, 3.6)
            S["lid_down"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
            _l_go(S["lid_down"], t, 1.2)
            _set_sub(3, t)
    elif S["sub"] == 3:
        if S["l_move"].done(t, 0.3):
            S["l_grip"] = S["contact_lid"] - 0.004
            _set_sub(4, t)
    elif S["sub"] == 4:
        if t - S["t_sub"] >= 0.6:
            S["lid_tool_off"] = o["lt"] - o["lid"]
            S["lt_grip_z"] = float(o["lt"][2])
            S["lid_seat_z"] = float(o["lid"][2])
            S["l_z"] = float(S["l_des"][2])
            S["z_down"] = float(S["l_des"][2])
            S["l_corr"] = np.zeros(3)
            _set_phase("open", t)


def _lid_z_to(target, speed=0.10):
    S["l_z"] += _clamp(target - S["l_z"], -speed * DT, speed * DT)


def _pour_reset(o, t):
    S["v_pour0"] = o["flask_ml"]
    S["dish_pour0"] = o["dish_ml"]
    S["spill_pour0"] = o["spilled"]
    S["flow_on"] = False
    S["typed"] = False
    S["type2"] = False
    S["zf"] = 0.0
    S["th_first"] = None
    S["fmax"] = F_MAX
    S["spill_seen"] = False
    S["spill_hist"] = []


def _ph_open(o, t):
    """The critical five seconds: lid off, pour, lid on."""
    sub = S["sub"]
    lid_dy = o["lt"][1] - S["lid_down"][1]          # how far the lid hand is to +Y of the dish
    flask_dx = o["pt"][0] - S["g_pour"][0]           # how far the flask is +X of the pouring spot
    topen = t - S["t_open0"] if "t_open0" in S else 0.0
    S["opened"] = True
    e = o["base"][:2] - o["lid"][:2]                 # what the lid still has to move to be centred
    en = float(np.linalg.norm(e))
    e_prev = S.get("e_prev", e)
    e_speed = float(np.linalg.norm(e - e_prev)) / DT
    S["e_prev"] = e

    if sub == 0:
        # --- lid straight up
        _hold_tilt_staged(o)
        _lid_z_to(S["z_down"] + LID_LIFT, speed=0.15)
        rise = o["lid"][2] - S["lid_seat_z"]
        if o["lt"][2] - S["lt_grip_z"] > 0.012 and rise < 0.003 and o["seated"]:
            # the hand went up without the lid: nothing is open yet, so take it again (twice at most)
            S["lid_tries"] = S.get("lid_tries", 0) + 1
            S["l_grip"] = 0.04
            if S["lid_tries"] <= 2:
                _set_sub(9, t)
            else:
                S["abort"] = True
                S["t_closed"] = t
                _set_phase("close", t)
            return
        if rise >= 0.015 or t - S["t_sub"] > 0.6:
            away = S["lid_down"].copy()
            away[1] += LID_AWAY
            S["lid_away"] = away
            _l_go(away, t, 0.5, lead=True)
            _set_sub(1, t)
    elif sub == 1:
        # --- lid sideways; flask comes in once the lid hand is far enough
        _lid_z_to(S["z_down"] + LID_LIFT, speed=0.15)
        _hold_tilt_staged(o)
        if lid_dy >= 0.075 or t - S["t_sub"] > 1.2:
            _p_go(S["g_pour"], t, 0.34, lead=True)
            _pour_reset(o, t)
            _set_sub(2, t)
    elif sub == 2:
        # --- flask arriving: bring the tilt up to just under the spill angle once the lip is over the dish
        # (the tilt stays well under the spill angle until the lip is inside the flame circle)
        _lid_z_to(S["z_down"] + LID_LIFT, speed=0.15)
        if "stage_below" in S:
            _hold_tilt_staged(o)
        elif _lip_dist(o) < LIP_FLAME_OK + 0.013:
            _servo_tilt(o, S["th"] - 0.6, rate=8.0)       # nearly there: take up half of the reserve
        if (_lip_dist(o) < LIP_FLAME_OK and lid_dy >= 0.105) or t - S["t_sub"] > 1.5:
            S["t_pour0"] = t
            # as gentle as the clock allows: time left for pouring, less ramp-up, taper and half a second spare
            budget = S["t_cut_latest"] - topen
            S["fmax"] = _clamp(TARGET_ML / max(budget - 0.95, 0.3), F_MIN, F_MAX)
            S["log"]["fmax"] = S["fmax"]
            _set_sub(3, t)
    elif sub == 3:
        # --- pour, regulating the flow on what is observed
        _lid_z_to(S["z_down"] + LID_LIFT, speed=0.15)
        _pour_control(o, t, topen)
    elif sub == 4:
        # --- flow is being stopped: tip back, wait for the last agar to leave the lip
        if t - S["t_sub"] > 0.25:
            _servo_tilt(o, _th_back())
        if o["flow"] <= 1e-6:
            S["zero_count"] = S.get("zero_count", 0) + 1
        else:
            S["zero_count"] = 0
        if S["zero_count"] >= 2 or t - S["t_sub"] > 0.8:
            _p_go(S["g_stage"], t, 0.34, lead=True)
            S["log"]["poured"] = S["v_pour0"] - o["flask_ml"]
            S["log"]["t_flow_stop"] = topen
            _set_sub(5, t)
    elif sub == 5:
        # --- flask leaving; lid starts back as soon as the neck is on its way out
        _servo_tilt(o, _th_back())
        if flask_dx >= 0.015 or t - S["t_sub"] > 0.8:
            back = S["lid_down"].copy()
            S["l_corr"] = np.zeros(3)
            _l_go(back, t, 0.5, lead=True)
            S["corr_wait"] = 0
            _set_sub(6, t)
    elif sub == 6:
        # --- lid travelling back at lift height; when it has come to rest over the base, go down
        _servo_tilt(o, _th_back())
        if S["l_move"].done(t):
            S["corr_wait"] = max(0, S["corr_wait"] - 1)
            if en < 0.0010 and e_speed < 0.03:
                _set_sub(7, t)
            elif e_speed < 0.004 and en >= 0.0006 and S["corr_wait"] == 0:
                # the hand has come to rest off-centre: shift it by what is missing, once, and look again
                S["l_corr"][:2] += 0.8 * e
                S["corr_wait"] = 6
            elif S["l_move"].done(t, 1.2):
                _set_sub(7, t)
    elif sub == 7:
        # --- descent onto the base (held up if the lid drifts off-centre while still above the rim)
        _servo_tilt(o, _th_back())
        above = o["lid"][2] - S["lid_seat_z"]
        if en > 0.0017 and above > 0.0085 and t - S["t_sub"] < 1.0:
            if above < LID_CLEAR - 0.001:
                _lid_z_to(S["z_down"] + LID_CLEAR, speed=0.12)
            if e_speed < 0.004 and S["corr_wait"] == 0:
                S["l_corr"][:2] += 0.8 * e
                S["corr_wait"] = 6
            S["corr_wait"] = max(0, S["corr_wait"] - 1)
            return
        _lid_z_to(S["z_down"], speed=0.12)
        down = S["l_z"] <= S["z_down"] + 1e-6
        if o["seated"] and down and above <= 0.0012:
            S["log"]["open_s"] = topen
            S["t_closed"] = t
            _set_phase("close", t)
        elif down and t - S["t_sub"] > 0.7:
            if o["seated"]:
                S["log"]["open_s"] = topen
                S["t_closed"] = t
                _set_phase("close", t)
            elif S.get("reseat_tries", 0) < 4:
                S["reseat_tries"] = S.get("reseat_tries", 0) + 1
                S["corr_wait"] = 0
                _set_sub(8, t)       # caught on the rim: lift clear, centre again
            elif t - S["t_sub"] > 2.0:
                S["t_closed"] = t
                _set_phase("close", t)
    elif sub == 9:
        # --- lid was not taken: open hand back down around it ...
        _hold_tilt_staged(o)
        _lid_z_to(S["z_down"], speed=0.10)
        if t - S["t_sub"] > 0.6 and S["l_z"] <= S["z_down"] + 1e-6:
            S["l_grip"] = S["contact_lid"] - 0.006
            _set_sub(10, t)
    elif sub == 10:
        # --- ... close again and start the opening afresh
        _hold_tilt_staged(o)
        if t - S["t_sub"] > 0.7:
            S["lid_seat_z"] = float(o["lid"][2])
            S["lt_grip_z"] = float(o["lt"][2])
            _set_sub(0, t)
    elif sub == 8:
        _servo_tilt(o, _th_back())
        _lid_z_to(S["z_down"] + LID_CLEAR, speed=0.12)
        near = S["l_z"] >= S["z_down"] + LID_CLEAR - 0.0005
        S["corr_wait"] = max(0, S["corr_wait"] - 1)
        if near and en < 0.0008 and e_speed < 0.02:
            _set_sub(7, t)
        elif near and e_speed < 0.004 and S["corr_wait"] == 0:
            S["l_corr"][:2] += 0.8 * e
            S["corr_wait"] = 6
        elif t - S["t_sub"] > 1.2:
            _set_sub(7, t)


def _pour_control(o, t, topen):
    """Regulate the outflow on flow_ml_s / flask_ml and stop so that the dish ends at TARGET_ML.

    Two kinds of flask behaviour are covered without knowing which one the bench has:
      * 'rate' type  - the flask spills whatever no longer fits, so flow follows the tilt RATE;
      * 'store' type - agar piles up above the lip and drains with a head, so flow follows the tilt ANGLE.
    E (mL standing above the lip) is estimated from the observed tilt and the volume gone, using the
    capacity slope c of the flask geometry; E ~ 0 means 'rate' type.
    """
    q = o["flow"]
    tilt = o["tilt"]
    poured = S["v_pour0"] - o["flask_ml"]
    spill_inc = o["spilled"] - S["spill_pour0"]
    pred = S["dish_pour0"] + poured - spill_inc           # in the dish once everything in the air has landed
    remaining = TARGET_ML - pred
    c = S["c_est"]
    tau_rot = S.get("tau_rot", 0.12)

    hist = S["spill_hist"]
    hist.append(o["spilled"])
    if len(hist) > 6:
        hist.pop(0)
    spill_rising = o["spilled"] - hist[0] > 0.02
    if spill_inc > 0.25 and not S["spill_seen"]:
        # the stream is missing the dish: almost certainly thrown too far towards -X.  Pour more gently
        # and move the lip as far +X as the flame rule allows.
        S["spill_seen"] = True
        S["t_spill_seen"] = t
        S["fmax"] = 10.0
        lip = o["lip"][:2]
        d = float(np.linalg.norm(lip - S["flame_xy"]))
        room = _clamp(S["flame_r"] - 0.003 - d, 0.0, 0.008)
        if room > 0.0005:
            _p_go(S["p_des"] + np.array([room, 0.0, 0.0]), t, 0.15)
    # the spill allowance is nearly used up and agar is still going astray: stop pouring
    spill_stop = (S["spill_seen"] and t - S.get("t_spill_seen", t) > 0.45 and spill_rising
                  and o["spilled"] >= S["max_spill"] - 1.0)

    if not S["flow_on"] and (q > 1e-6 or poured > 0.02):
        S["flow_on"] = True
        S["th_first"] = tilt
        S["poured_first"] = poured
        S["t_flow_on"] = t
    E = 0.0
    if S["flow_on"]:
        E = max(0.0, c * (tilt - S["th_first"]) - (poured - S["poured_first"]))
    over = E / c
    if S["flow_on"] and not S["typed"]:
        if q >= 5.0:
            S["typed"], S["type2"] = True, E > 0.3 * q + 3.0
        elif E > 6.0:
            S["typed"], S["type2"] = True, True
        elif t - S["t_flow_on"] > 0.5:
            S["typed"], S["type2"] = True, E > 3.0

    # agar that will still leave after the cut-off is commanded
    tau_c = S.get("t_dead", 0.04) + 0.015
    if S["type2"]:
        tau_c += 0.4 * tau_rot * math.log((over + CUT_STEP) / CUT_STEP)
    t_cut = S["t_cut_latest"]
    if remaining <= q * tau_c + 0.10 or topen >= t_cut or tilt > S["th"] + 16.0 or spill_stop:
        S["th_cut"] = tilt
        S["p_theta"] -= (over + CUT_STEP)
        S["zero_count"] = 0
        S["log"]["cut_flow"] = q
        S["log"]["cut_pred"] = pred
        S["log"]["t_cut"] = topen
        S["log"]["type2"] = S["type2"]
        S["log"]["E_cut"] = E
        _set_sub(4, t)
        return

    fstar = _clamp(3.0 * remaining + 3.0, 9.0, S["fmax"])
    left = t_cut - 0.25 - topen
    if left < 1.0:
        fstar = max(fstar, min(45.0, remaining / max(left, 0.12)))

    if not S["flow_on"]:
        # up to just under the measured spill angle quickly (judged on the command, which the flask
        # follows with a lag), then on at about the rate that gives the wanted flow
        if S["p_theta"] < S["th"] + S.get("cmd_off0", 0.0) - 0.30:
            w = 9.0
        else:
            w = 1.5 * fstar / c
            if t - S["t_pour0"] > 0.7:
                w = 3.0 * fstar / c                    # nothing yet: the spill angle has drifted, look faster
    elif S["type2"]:
        # tilt already commanded but not yet reached by the flask counts as agar on its way
        ahead = max(0.0, (S["p_theta"] - tilt) - S.get("cmd_off0", 0.0))
        r = _clamp((fstar / max(q, 0.3)) ** (2.0 / 3.0), 0.25, 3.0)
        u = fstar + 10.0 * (E * r - (E + 0.8 * c * ahead))
        w = u / c
    else:
        S["zf"] += (1.0 * (fstar - q) - S["zf"]) * (DT / 0.2)
        w = (fstar + S["zf"]) / c
        if not S["typed"] and q < 3.0:
            w = 2.5 * fstar / c
    w = _clamp(w, -15.0, 12.0)
    if S["p_theta"] >= THETA_MAX and w > 0.0:
        w = 0.0
    if tilt - S["th"] > 10.0 and w > 0.0:
        w = min(w, 1.0)
    S["p_theta"] += w * DT


def _ph_close(o, t):
    """Let go of the lid, lid arm up and away; meanwhile the flask is raised."""
    if S["sub"] == 0:
        S["l_grip"] = 0.04
        _servo_tilt(o, _th_back())
        if t - S["t_sub"] >= 0.45:
            S["l_des"] = np.array([S["l_pos"][0], S["l_pos"][1], S["l_z"]])
            S["l_corr"] = np.zeros(3)
            S.pop("l_z", None)
            S["l_move"] = None
            up = S["l_des"].copy()
            up[2] = S["lid_home"][2]
            _l_go(up, t, 0.8)
            _set_phase("p_raise", t)


def _ph_p_raise(o, t):
    """Flask up to carrying height (still tipped), lid arm to its parking place."""
    if S["sub"] == 0:
        if "th" in S and not S.get("abort"):
            _servo_tilt(o, _th_back())
        target = S["p_des"].copy()
        target[2] = Z_CARRY
        _p_go(target, t, 0.9)
        _set_sub(1, t)
    elif S["sub"] == 1:
        lid_ok = S["l_move"] is None or S["l_move"].done(t, 0.1)
        if lid_ok and S["l_des"][1] < S["lid_park"][1] - 0.01:
            park = S["l_des"].copy()
            park[1] = S["lid_park"][1]
            _l_go(park, t, 0.9)
        far = o["lt"][1] - S["dish_xy"][1] >= 0.12 and o["lt"][2] >= 0.09
        if S["p_move"].done(t, 0.1) and (far or t - S["t_sub"] > 4.0):
            _set_phase("p_home", t)


def _ph_p_home(o, t):
    """Carry the flask home while standing it upright, set it down, let go, back off."""
    sub = S["sub"]
    if sub == 0:
        target = np.array([S["flask_home"][0], S["flask_home"][1], Z_CARRY])
        _p_go(target, t, 2.2)
        S["th_from"] = S["p_theta"]
        _set_sub(1, t)
    elif sub == 1:
        x = (t - S["t_sub"]) / 2.2
        S["p_theta"] = S["th_from"] * (1.0 - _smooth(x))
        if S["p_move"].done(t, 0.1):
            _set_sub(2, t)
    elif sub == 2:
        # make it really upright (the flask may have turned a little in the fingers)
        S["p_theta"] -= _clamp(0.15 * o["tilt_signed"], -0.3, 0.3)
        if t - S["t_sub"] > 0.5 and abs(o["tilt_signed"]) < 0.4 or t - S["t_sub"] > 1.5:
            # put the foot back over its place
            d = S["flask_home"][:2] - o["flask"][:2]
            n = float(np.linalg.norm(d))
            if n > 0.02:
                d *= 0.02 / n
            target = S["p_des"].copy()
            target[:2] += d
            target[2] = S["pour_home"][2] + 0.006
            _p_go(target, t, 1.1)
            _set_sub(3, t)
    elif sub == 3:
        foot = o["flask"][2] - S["flask_home"][2]
        if S["p_move"].done(t, 0.1) or foot < 0.003:
            S["z_touch"] = float(S["p_des"][2])
            S["p_move"] = None
            S["foot_prev"] = foot
            S["stall"] = 0
            _set_sub(4, t)
    elif sub == 4:
        # last millimetres slowly, until the foot is (nearly) on the bench
        foot = o["flask"][2] - S["flask_home"][2]
        S["stall"] = S["stall"] + 1 if foot > S["foot_prev"] - 0.00005 else 0
        S["foot_prev"] = foot
        going = foot > 0.0012 and S["z_touch"] > S["pour_home"][2] - 0.004 and t - S["t_sub"] < 2.5
        if going and S["stall"] < 8:
            S["z_touch"] -= 0.010 * DT
            S["p_des"] = np.array([S["p_des"][0], S["p_des"][1], S["z_touch"]])
        else:
            _set_sub(5, t)
    elif sub == 5:
        if t - S["t_sub"] >= 0.25:
            S["p_grip"] = 0.035
            _set_sub(6, t)
    elif sub == 6:
        if t - S["t_sub"] >= 0.6:
            target = S["p_des"].copy()
            target[1] -= 0.10
            _p_go(target, t, 0.9)
            _set_sub(7, t)
    elif sub == 7:
        lid_ok = S["l_move"] is None or S["l_move"].done(t, 0.2)
        if S["p_move"].done(t, 0.3) and lid_ok:
            _set_phase("done", t)


_PHASES = {
    "start": _ph_start,
    "grasp": _ph_grasp,
    "lift": _ph_lift,
    "regrasp": _ph_regrasp,
    "carry": _ph_carry,
    "scan": _ph_scan,
    "cal_back": _ph_cal_back,
    "stage": _ph_stage,
    "lid_fetch": _ph_lid_fetch,
    "open": _ph_open,
    "close": _ph_close,
    "p_raise": _ph_p_raise,
    "p_home": _ph_p_home,
}
