"""Pour one agar plate with two Panda arms (first-try track).

Plan, in order:

 1. `lid` hand parks 20 cm to the +Y side so the space over the dish is free.
 2. `pour` hand takes the flask by the neck, lifts it, carries it to the dish and tips it
    towards -X with the pouring lip held over the dish (9.5 cm from the flame).
 3. With the dish still CLOSED the flask is tipped slowly until the very first agar leaves it.
    That finds the tilt at which this flask, with this much agar, starts to flow.  The flask
    is tipped straight back (a fraction of a mL is lost on the lid) and waits 0.7 deg short
    of that tilt, about 7 cm back from the dish.
 4. `lid` hand comes back, takes the lid, lifts it 3 cm and carries it 14.5 cm to +Y.
 5. The flask moves in, tips to the known tilt and pours under closed-loop control of the
    flow (flask_ml / flow_ml_s) until the dish should hold about 22 mL, then tips back.
 6. The flask backs out, the lid goes back on, is released; the flask is stood back where it
    came from and released.

Everything is event driven from the observation (tool poses, flask tilt, lid/dish poses, liquid
numbers); the durations below are command profiles, not assumptions about tracking.  How far the
tools run behind their commands is measured on the early free moves and, while the dish is open,
the commands are sent that much ahead along the path.
"""

import math

import numpy as np

S = {}

# ----------------------------------------------------------------------------- numbers
Z_CARRY = 0.215        # tool height while the flask is upright / little tilted
Z_POUR = 0.132         # tool height when tipped ~90 deg (hand is 21 cm wide: keep it off the bench)
TH_CARRY = 60.0        # tilt reached while travelling to the dish (deg)
LIP_FLAME = 0.095      # horizontal distance flame -> pouring lip while tipping / pouring (limit 0.10)
STAGE_TOOL_DX = 0.100  # waiting place: tool this far beyond the dish centre in +X
STAGE_MARGIN = 0.70    # deg short of the flow threshold while waiting / moving in
PARK_DY = 0.20         # lid hand parking offset (+Y)
AWAY_DY = 0.145        # where the lid is held during the pour (+Y of the dish)
LID_T = 0.44           # seconds for the lid's sideways move, each way
LID_LIFT = 0.030       # lid carried this high above its seat
LID_HOVER = 0.015      # hover height above the seat before the final drop
DISH_GOAL_ML = 22.7    # where the flow controller aims (window 15..25, floor covered from ~21)
C_PRIOR = 18.0         # mL per degree of tilt near the threshold (from the flask geometry)
LEAD_GAIN = 0.85       # share of the measured tracking lag that is compensated by commanding ahead
LEAD_MAX_S = 0.20      # never lead by more than this many seconds of motion ...
LEAD_MAX_M = 0.08      # ... or this many metres
LID_LEAD = ("lift", "away_move", "away", "return")       # phases in which the dish is open: follow the path closely
POUR_LEAD = ("advance", "pour", "stop", "retreat")
LID_LAG_FROM = ("to_park", "to_above")                   # free moves used to measure how far each tool lags
POUR_LAG_FROM = ("approach", "lift", "carry")


# ----------------------------------------------------------------------------- small maths
def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def _quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _seg(p0, p1, tau, T):
    return p0 + (p1 - p0) * _smooth(tau / T)


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _tilt_quat(th_deg):
    """Tool orientation for a flask tipped th_deg towards -X (rotation about bench +Y by -th)."""
    a = -math.radians(th_deg)
    return _qmul(np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]), S["q0p"])


def _lip_off(th_deg):
    """Vector tool point -> pouring lip for a flask held on its axis and tipped th_deg to -X."""
    th = math.radians(th_deg)
    u = np.array([-math.sin(th), 0.0, math.cos(th)])    # flask axis
    d = np.array([-math.cos(th), 0.0, -math.sin(th)])   # across the rim, downhill
    return (S["H"] - S["h_g"]) * u + S["r_n"] * d


def _z_sched(th_deg):
    if th_deg <= TH_CARRY:
        return Z_CARRY
    if th_deg >= 82.0:
        return Z_POUR
    return Z_CARRY + (Z_POUR - Z_CARRY) * (th_deg - TH_CARRY) / (82.0 - TH_CARRY)


def _search_rate(thf, t):
    """How fast to tip (deg/s) while looking for the first flow, by the flask's real tilt."""
    if thf < 70.0:
        r = 12.0
    elif thf < 80.0:
        r = 5.0
    elif thf < 84.0:
        r = 1.5
    elif thf < 86.0:
        r = 0.8
    elif thf < 91.5:
        r = 0.4
    else:
        r = 0.6
    if t > 40.0:
        r = max(r, 1.0)
    return r


# ----------------------------------------------------------------------------- set-up
def _defaults():
    S["dt"] = 0.02
    S["c_lid"] = 0.0338
    S["c_pour"] = 0.0096
    S["lid_h"] = 0.0075
    S["inner_r"] = 0.0426
    S["H"] = 0.18
    S["r_n"] = 0.017
    S["flame_r"] = 0.10
    S["h_g"] = 0.162


def reset(info):
    S.clear()
    _defaults()
    try:
        S["dt"] = float(info.get("control_dt_s", 0.02))
        S["c_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
        S["c_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])
        S["lid_h"] = float(info["labware"]["dish"]["lid_height_m"])
        S["inner_r"] = float(info["labware"]["dish"]["inner_radius_m"])
        S["H"] = float(info["labware"]["flask"]["height_m"])
        S["r_n"] = float(info["labware"]["flask"]["neck_outer_radius_m"])
        S["flame_r"] = float(info["numbers"]["flame_radius_m"])
    except Exception as exc:  # keep the defaults
        print("policy: reset fell back to defaults:", repr(exc))


def _read(obs):
    ob = obs["objects"]
    o = {}
    o["ptool"] = np.array(obs["arms"]["pour"]["tool_pos"], float)
    o["pquat"] = np.array(obs["arms"]["pour"]["tool_quat"], float)
    o["popen"] = float(obs["arms"]["pour"]["opening"])
    o["ltool"] = np.array(obs["arms"]["lid"]["tool_pos"], float)
    o["lquat"] = np.array(obs["arms"]["lid"]["tool_quat"], float)
    o["lopen"] = float(obs["arms"]["lid"]["opening"])
    o["base"] = np.array(ob["dish_base"]["pos"], float)
    o["lid"] = np.array(ob["dish_lid"]["pos"], float)
    o["fpos"] = np.array(ob["flask"]["pos"], float)
    u = np.array(ob["flask"]["up"], float)
    o["fup"] = u / max(1e-9, float(np.linalg.norm(u)))
    o["flame"] = np.array(ob["flame"], float)
    o["thf"] = math.degrees(math.acos(_clip(float(o["fup"][2]), -1.0, 1.0)))
    rim = o["fpos"] + S["H"] * o["fup"]
    d = np.array([0.0, 0.0, -1.0]) + o["fup"][2] * o["fup"]
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-6 else np.array([-1.0, 0.0, 0.0])
    o["lip"] = rim + S["r_n"] * d
    liq = obs["liquid"]
    o["V"] = float(liq["flask_ml"])
    o["Q"] = float(liq["flow_ml_s"])
    o["D"] = float(liq["dish_ml"])
    o["Sp"] = float(liq["spilled_ml"])
    o["seated"] = bool(obs["lid_seated"])
    # tilt of the hand itself (flask axis is minus the tool x axis)
    R = _quat2mat(o["pquat"] / max(1e-9, float(np.linalg.norm(o["pquat"]))))
    o["thh"] = math.degrees(math.acos(_clip(-float(R[2, 0]), -1.0, 1.0)))
    return o


def _enter(arm, phase, t):
    S[arm] = phase
    S[arm + "_t0"] = t
    print("policy t=%6.2f  %s -> %s" % (t, "pour" if arm == "pp" else "lid ", phase))


def _start(t, o):
    if "dt" not in S:
        _defaults()
    # pour arm
    q = o["pquat"] / float(np.linalg.norm(o["pquat"]))
    ideal = np.array([0.5, -0.5, 0.5, 0.5])
    dot = float(np.dot(q, ideal))
    S["q0p"] = ideal * (1.0 if dot >= 0 else -1.0) if abs(dot) > 0.99985 else q
    S["pc"] = o["ptool"].copy()
    S["th"] = 0.0
    S["pg"] = 0.035
    S["f0"] = o["fpos"].copy()
    S["p_grasp"] = np.array([o["fpos"][0], o["fpos"][1], o["fpos"][2] + 0.162])
    S["p_start"] = o["ptool"].copy()
    S["corr"] = np.zeros(2)
    S["V0"] = o["V"]
    S["c_est"] = C_PRIOR
    S["ds"] = 0.0
    # lid arm
    S["q0l"] = o["lquat"] / float(np.linalg.norm(o["lquat"]))
    S["lc"] = o["ltool"].copy()
    S["lg"] = 0.04
    S["l_start"] = o["ltool"].copy()
    S["lid0"] = o["lid"].copy()
    S["dish0"] = o["base"].copy()
    S["z_g"] = float(o["lid"][2]) + 0.6 * S["lid_h"]
    S["l_park"] = np.array([o["lid"][0], o["lid"][1] + PARK_DY, float(o["ltool"][2])])
    # lip target: on the line flame -> dish centre, LIP_FLAME from the flame
    e = o["base"][:2] - o["flame"][:2]
    dist = float(np.linalg.norm(e))
    e = e / max(1e-9, dist)
    reach = _clip(LIP_FLAME, dist + 0.006, dist + 0.024)
    S["lip_xy"] = o["flame"][:2] + e * reach
    # bookkeeping
    S["t_open"] = 0.0
    S["flask_staged"] = False
    S["lid_ready"] = False
    S["topups"] = 0
    S["t_done"] = 1e9
    for arm in ("l", "p"):
        S["lag_num_" + arm], S["lag_den_" + arm], S["lead_" + arm] = 0.0, 0.0, 0.0
    _enter("pp", "approach", t)
    _enter("lp", "to_park", t)


def _thr(o):
    """Flask tilt at which flow starts for the volume now in the flask."""
    return S["th_star"] + (S["v_star"] - o["V"]) / S["c_est"]


def _hold_tilt(target, o, wmax=3.0):
    S["th"] += _clip(5.0 * (target - o["thf"]), -wmax, wmax) * S["dt"]


def _lip_follow(o, gain):
    """Slow integral correction that keeps the observed lip on its target."""
    err = (S["lip_xy"] + np.array([S["ds"], 0.0])) - o["lip"][:2]
    S["corr"] = np.clip(S["corr"] + gain * err, -0.012, 0.012)


def _advance_step(o, xd):
    """Move the flask in from its waiting place, never ahead of the lid hand clearing the way."""
    s_l = float(o["ltool"][1] - S["dish0"][1])
    u_next = min(1.0, S["adv_u"] + S["dt"] / 0.42)
    ds_next = S["d_stage"] * (1.0 - _smooth(u_next))
    x_next = float(S["pc"][0]) - (S["ds"] - ds_next)
    x_gate = xd + 0.078 + S["lean"]
    S["p_x_min"] = x_gate if s_l < 0.132 else -1e9          # also holds back the lead (see _action)
    if not (x_next < x_gate and s_l < 0.132):
        S["adv_u"] = u_next
        S["ds"] = ds_next


def _pour_xy():
    return S["lip_xy"] + np.array([S["ds"], 0.0]) - _lip_off(S["th"])[:2] + S["corr"]


# ----------------------------------------------------------------------------- pour arm
def _pour_fsm(t, o):
    dt = S["dt"]
    ph = S["pp"]
    tau = t - S["pp_t0"]
    xd = float(o["base"][0])

    if ph == "approach":
        S["pc"] = _seg(S["p_start"], S["p_grasp"], tau, 1.6)
        if tau >= 1.6 and (float(np.linalg.norm(o["ptool"] - S["p_grasp"])) < 0.002 or tau >= 2.8):
            _enter("pp", "close", t)

    elif ph == "close":
        c = S["c_pour"] + 0.0015
        if tau < 0.5:
            S["pg"] = 0.035 + (c - 0.035) * (tau / 0.5)
        elif tau < 0.8:
            S["pg"] = c * (1.0 - (tau - 0.5) / 0.3)
        else:
            S["pg"] = 0.0
        if (tau >= 1.25 and o["popen"] <= S["c_pour"] + 0.0012) or tau >= 2.6:
            S["h_g"] = _clip(float(o["ptool"][2] - o["fpos"][2]), 0.150, 0.172)
            if o["popen"] < S["c_pour"] - 0.005:
                print("policy: warning, pour fingers closed further than the neck (opening %.4f)" % o["popen"])
            S["p_lift"] = np.array([S["p_grasp"][0], S["p_grasp"][1], Z_CARRY])
            _enter("pp", "lift", t)

    elif ph == "lift":
        S["pc"] = _seg(S["p_grasp"], S["p_lift"], tau, 1.0)
        if tau >= 1.15:
            xy = S["lip_xy"] - _lip_off(TH_CARRY)[:2]
            S["p_carry"] = np.array([xy[0], xy[1], Z_CARRY])
            _enter("pp", "carry", t)

    elif ph == "carry":
        T = 2.4
        S["th"] = TH_CARRY * _smooth(tau / T)
        S["pc"] = _seg(S["p_lift"], S["p_carry"], tau, T)
        if tau >= T + 0.25:
            S["prev_thf"], S["prev_V"] = o["thf"], o["V"]
            _enter("pp", "tilt", t)

    elif ph == "tilt":
        flowing = o["Q"] > 0.005 or o["V"] < S["prev_V"] - 0.004 or o["V"] < S["V0"] - 0.02
        if flowing:
            S["th_star"] = S["prev_thf"]
            S["v_star"] = S["prev_V"]
            S["rate_det"] = _search_rate(S["prev_thf"], t)
            S["th_cmd_det"] = S["th"]
            S["q_cal"] = o["Q"]
            S["zero_n"] = 0
            print("policy t=%6.2f  first flow at flask tilt %.3f deg (hand %.3f), flask %.2f mL" %
                  (t, o["thf"], S["th"], o["V"]))
            _enter("pp", "backoff", t)
            S["th"] -= 8.0 * dt
        else:
            S["prev_thf"], S["prev_V"] = o["thf"], o["V"]
            rate = _search_rate(o["thf"], t)
            if S["th"] - o["thh"] > 3.0:      # the hand is not following (joint limit?)
                rate = 0.0
            S["th"] += rate * dt
            if o["thf"] > 80.0:
                _lip_follow(o, 0.03)
            if S["th"] >= 106.0 or t > 46.0:
                # nothing came out within reach / in time: leave the dish closed and put the flask back
                print("policy t=%6.2f  no flow found up to %.1f deg: giving the pour up" % (t, o["thf"]))
                S["gave_up"] = True
                S["lean"] = 0.0
                S["d_stage"] = _clip((xd + STAGE_TOOL_DX) - float(S["pc"][0]), 0.04, 0.085)
                S["th_hold"] = o["thf"] - 4.0
                _enter("pp", "retreat", t)
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], _z_sched(S["th"])])

    elif ph == "backoff":
        if tau <= 0.07:
            S["q_cal"] = max(S["q_cal"], o["Q"])
        if o["thf"] > S["th_star"] - 0.9 and S["th"] > S["th_cmd_det"] - 1.8:
            S["th"] -= 8.0 * dt
        S["zero_n"] = S["zero_n"] + 1 if o["Q"] <= 1e-6 else 0
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], _z_sched(S["th"])])
        if (S["zero_n"] >= 10 and tau >= 0.5) or tau > 2.5:
            c_cal = S["q_cal"] / max(1e-6, S["rate_det"])
            if c_cal >= 2.5:
                S["c_est"] = _clip(c_cal, 9.0, 30.0)
            # a step-like first flow of the size the geometry predicts: trust the slope, adapt it only a little
            S["c_lo"], S["c_hi"] = (0.7 * S["c_est"], 1.4 * S["c_est"]) if c_cal >= 9.0 else (2.0, 60.0)
            print("policy t=%6.2f  threshold %.3f deg at %.2f mL; lost %.2f mL; c_cal %.1f -> c_est %.1f mL/deg" %
                  (t, S["th_star"], S["v_star"], S["V0"] - o["V"], c_cal, S["c_est"]))
            _enter("pp", "to_stage", t)

    elif ph == "to_stage":
        if tau <= dt * 1.5:
            # away from 90 deg the 21 cm wide hand leans along X: keep that much more room to the lid hand
            S["lean"] = 0.105 * max(abs(math.cos(math.radians(S["th"] - 1.0))),
                                    abs(math.cos(math.radians(S["th"] + 3.5))))
            S["d_stage"] = _clip((xd + STAGE_TOOL_DX + S["lean"]) - float(S["pc"][0]), 0.04, 0.10)
            S["z_from"] = float(S["pc"][2])
        S["ds"] = S["d_stage"] * _smooth(tau / 0.9)
        _hold_tilt(_thr(o) - STAGE_MARGIN, o)
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], S["z_from"] + (Z_POUR - S["z_from"]) * _smooth(tau / 0.9)])
        if tau >= 1.0 and (o["ptool"][0] >= xd + STAGE_TOOL_DX + S["lean"] - 0.012 or tau > 2.0):
            S["flask_staged"] = True
            _enter("pp", "staged", t)

    elif ph == "staged":
        _hold_tilt(_thr(o) - STAGE_MARGIN, o)
        _lip_follow(o, 0.02)
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], Z_POUR])
        s_l = float(o["ltool"][1] - S["dish0"][1])
        lid_up = o["lid"][2] >= S["lid0"][2] + 0.008 and float(o["lid"][1] - S["dish0"][1]) >= 0.02
        if S["lp"] in ("away_move", "away") and s_l >= 0.03 and lid_up:
            S["adv_u"] = 0.0
            _enter("pp", "advance", t)
        elif S["lp"] == "away" and t - S["lp_t0"] > 1.5 and not lid_up:
            # the lid did not come with the hand: never pour onto a closed dish
            print("policy t=%6.2f  the lid is not in the hand: giving the pour up" % t)
            S["gave_up"] = True
            S["p_from"] = S["pc"].copy()
            S["p_home"] = np.array([S["f0"][0], S["f0"][1], 0.20])
            _enter("pp", "home_move", t)

    elif ph == "advance":
        _advance_step(o, xd)
        _hold_tilt(_thr(o) - STAGE_MARGIN, o)
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], Z_POUR])
        if S["adv_u"] >= 0.85:
            S["v_p0"], S["sp_p0"], S["d_p0"] = o["V"], o["Sp"], o["D"]
            S["need"] = DISH_GOAL_ML - o["D"]
            S["t_p0"] = t
            S["qb"], S["qe"] = 20.0, 10.0
            S["q_lp"], S["w_lp"], S["thf_prev"] = 0.0, 0.0, o["thf"]
            S["spill_react"] = False
            S["thr_at_entry"] = _thr(o)
            S["th_cmd_thr"] = S["th"] + (S["thr_at_entry"] - o["thf"])     # hand command at which flow should start
            S["th_cap"] = min(108.0, S["th"] + 9.0)
            # the lid needs about this long to be back on after the pour stops
            S["open_budget"] = 5.0 - 0.15 - (0.9 + 3.0 * max(S.get("lag_l", 0.1), S.get("lag_p", 0.1)))
            S["abort"] = False
            _enter("pp", "pour", t)

    elif ph == "pour":
        if S["adv_u"] < 1.0:
            _advance_step(o, xd)
        out = (S["v_p0"] - o["V"]) - max(0.0, o["Sp"] - S["sp_p0"])
        Q = o["Q"]
        c = S["c_est"]
        r = S["need"] - (out + Q * 0.12)
        spilt = o["Sp"] - S["sp_p0"]
        still_missing = False
        if S["spill_react"] and t >= S["sp_react_t"] + 0.4:
            if "sp_ref" not in S:
                S["sp_ref"] = spilt                    # what was already on its way when the pour was slowed
            still_missing = spilt - S["sp_ref"] > 0.8
        if r > 0.0 and (still_missing or spilt > 9.0 or S["t_open"] > S["open_budget"]):
            # agar keeps missing the dish, or the dish has been open too long: stop here whatever is in it
            print("policy t=%6.2f  pour cut short (spilt %.2f mL, open %.2f s)" % (t, spilt, S["t_open"]))
            S["abort"] = True
            r = 0.0
        if r <= 0.0:
            S["p_x_min"] = -1e9
            S["thf_stop"], S["th_cmd_stop"], S["zero_n"] = o["thf"], S["th"], 0
            S["out_stop"] = out
            _enter("pp", "stop", t)
            S["th"] -= 12.0 * dt
        else:
            if Q <= 1e-6 and (out < 0.05 or S["topups"] > 0):
                # not flowing yet: close the known gap to the threshold quickly, then creep through it
                creep = _clip(min(S["qb"], 3.0 * r + 4.0) / c, 0.3, 1.5)
                gap = (_thr(o) - (0.03 if S["topups"] == 0 else 0.25)) - o["thf"]
                # the command leads the flask, so brake on the command as well
                gap = min(gap, S["th_cmd_thr"] + (_thr(o) - S["thr_at_entry"]) - 0.06 - S["th"])
                w = _clip(8.0 * gap, 0.0, 2.5) + creep
                lip_d = float(np.linalg.norm(o["lip"][:2] - o["flame"][:2]))
                lip_v = (lip_d - S.get("lip_d_prev", lip_d)) / dt
                swinging_out = lip_d + 0.15 * max(0.0, lip_v) > S["flame_r"] - 0.001
                if lip_d > S["flame_r"] - 0.0015 or swinging_out or S["adv_u"] < 1.0:
                    # lip not yet inside the 10 cm circle: come close to the threshold but do not cross it
                    w = _clip(8.0 * min(gap - 0.20, (_thr(o) - 0.30) - o["thf"]), -1.0, 2.5)
            else:
                qd = _clip(S["qe"] + (r - 2.0) * (S["qb"] - S["qe"]) / 3.5, S["qe"], S["qb"])
                if "t_flow0" not in S:
                    S["t_flow0"] = t
                qd = min(qd, 9.0 + 90.0 * (t - S["t_flow0"]))        # bring the stream up smoothly, no gush
                w = qd / c + (0.5 / c) * (qd - Q)
                w = _clip(w, -1.5, _clip(1.5 * S["qb"] / c, 1.0, 6.0))
            if S["th"] >= S["th_cap"] or S["th"] - o["thh"] > 3.0:     # out of reach: do not wind up
                w = min(w, 0.0)
            S["th"] += w * dt
            # learn mL per degree from what the flask is actually doing
            w_meas = (o["thf"] - S["thf_prev"]) / dt
            S["q_lp"] += 0.25 * (Q - S["q_lp"])
            S["w_lp"] += 0.25 * (w_meas - S["w_lp"])
            if S["q_lp"] > 2.5 and S["w_lp"] > 0.1:
                cm = _clip(S["q_lp"] / S["w_lp"], 0.4 * c, 2.5 * c)
                S["c_est"] = _clip(c + 0.12 * (cm - c), S.get("c_lo", 2.0), S.get("c_hi", 60.0))
            # agar missing the dish: it can only be overshooting towards -X
            if (o["Sp"] - S["sp_p0"]) > 0.3 and not S["spill_react"]:
                S["spill_react"] = True
                S["sp_react_t"] = t
                S["qb"], S["qe"] = 10.0, 6.0
                e = S["lip_xy"] - o["flame"][:2]
                n = float(np.linalg.norm(e))
                S["lip_xy"] = o["flame"][:2] + e / n * min(n + 0.003, S["flame_r"] - 0.002)
                print("policy t=%6.2f  agar is missing the dish; slowing the pour" % t)
        S["thf_prev"] = o["thf"]
        S["lip_d_prev"] = float(np.linalg.norm(o["lip"][:2] - o["flame"][:2]))
        if S["adv_u"] >= 1.0:
            _lip_follow(o, 0.02)
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], Z_POUR])

    elif ph == "stop":
        S["zero_n"] = S["zero_n"] + 1 if o["Q"] <= 1e-6 else 0
        if o["thf"] > S["thf_stop"] - 1.2 and S["th"] > S["th_cmd_stop"] - 2.2:
            S["th"] -= 12.0 * dt
        elif S["zero_n"] == 0 and tau > 0.3 and S["th"] > S["th_cmd_stop"] - 8.0:
            S["th"] -= 12.0 * dt          # still flowing: keep tipping back
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], Z_POUR])
        if (S["zero_n"] >= 2 and o["thf"] <= S["thf_stop"] - 0.4) or tau > 1.5:
            out = (S["v_p0"] - o["V"]) - max(0.0, o["Sp"] - S["sp_p0"])
            pred = S["d_p0"] + out
            short = pred < 20.6 or (pred < 21.0 and S["t_open"] < 2.7)
            in_time = S["t_open"] + 0.6 < S["open_budget"]
            if short and in_time and S["topups"] < 2 and S["zero_n"] >= 2 and not S["abort"]:
                S["topups"] += 1
                S.pop("t_flow0", None)
                S["thr_at_entry"] = _thr(o)
                S["th_cmd_thr"] = S["th"] + (S["thr_at_entry"] - o["thf"]) - 0.2
                S["t_p0"] = t
                S["thf_prev"] = o["thf"]
                print("policy t=%6.2f  only %.2f mL so far: topping up" % (t, pred))
                _enter("pp", "pour", t)
            else:
                print("policy t=%6.2f  poured: %.2f mL left the flask, dish expected %.2f mL, open %.2f s" %
                      (t, out, pred, S["t_open"]))
                S["th_hold"] = o["thf"] - 1.2
                _enter("pp", "retreat", t)

    elif ph == "retreat":
        S["ds"] = S["d_stage"] * _smooth(tau / 0.42)
        _hold_tilt(S["th_hold"], o, 4.0)
        xy = _pour_xy()
        S["pc"] = np.array([xy[0], xy[1], Z_POUR])
        if tau >= 0.5 and (o["ptool"][0] >= xd + STAGE_TOOL_DX + S["lean"] - 0.012 or tau > 1.5):
            S["p_from"] = S["pc"].copy()
            S["p_home"] = np.array([S["f0"][0], S["f0"][1], 0.20])
            _enter("pp", "home_move", t)

    elif ph == "home_move":
        S["pc"] = _seg(S["p_from"], S["p_home"], tau, 1.1)
        if tau >= 1.2:
            S["th_from"] = S["th"]
            _enter("pp", "untilt", t)

    elif ph == "untilt":
        S["th"] = S["th_from"] * (1.0 - _smooth(tau / 2.0))
        z = 0.20 + (Z_CARRY - 0.20) * _smooth(tau / 0.6)
        S["pc"] = np.array([S["p_home"][0], S["p_home"][1], z])
        if tau >= 2.3:
            _enter("pp", "lower", t)

    elif ph == "lower":
        foot = float(o["fpos"][2])
        v = 0.07 if foot > 0.02 else (0.03 if foot > 0.006 else 0.012)
        z_floor = float(S["p_grasp"][2]) - 0.004
        S["pc"][2] = max(z_floor, float(S["pc"][2]) - v * dt)
        if S["pc"][2] <= z_floor + 1e-9 and "low_t" not in S:
            S["low_t"] = t
        resting = "low_t" in S and t - S["low_t"] > 0.8
        if foot <= 0.0012 or resting or tau > 9.0:
            S["pc"][2] = max(float(S["pc"][2]), float(o["ptool"][2]) - 0.0004)
            _enter("pp", "release", t)

    elif ph == "release":
        S["pg"] = min(0.035, 0.035 * tau / 0.3)
        if (tau >= 0.9 and o["popen"] >= 0.030) or tau >= 2.2:                  # fingers clear of the neck
            S["p_from"] = S["pc"].copy()
            _enter("pp", "leave", t)

    elif ph == "leave":
        S["pg"] = 0.035
        S["pc"] = _seg(S["p_from"], S["p_from"] + np.array([0.0, -0.10, 0.0]), tau, 1.3)
        if tau >= 1.5:
            _enter("pp", "done", t)


# ----------------------------------------------------------------------------- lid arm
def _lid_fsm(t, o):
    dt = S["dt"]
    ph = S["lp"]
    tau = t - S["lp_t0"]
    z_g = S["z_g"]
    xd, yd = float(S["dish0"][0]), float(S["dish0"][1])

    if ph == "to_park":
        S["lc"] = _seg(S["l_start"], S["l_park"], tau, 1.6)
        if tau >= 1.6:
            _enter("lp", "parked", t)

    elif ph == "parked":
        if S.get("gave_up"):
            _enter("lp", "done", t)
        elif S["flask_staged"]:
            S["l_from"] = S["lc"].copy()
            S["l_above"] = np.array([o["lid"][0], o["lid"][1], 0.07])
            _enter("lp", "to_above", t)

    elif ph == "to_above":
        S["lc"] = _seg(S["l_from"], S["l_above"], tau, 1.4)
        if tau >= 1.45:
            S["l_grasp"] = np.array([S["l_above"][0], S["l_above"][1], z_g])
            _enter("lp", "descend", t)

    elif ph == "descend":
        S["lc"] = _seg(S["l_above"], S["l_grasp"], tau, 1.1)
        if tau >= 1.1 and (float(np.linalg.norm(o["ltool"] - S["l_grasp"])) < 0.0015 or tau > 1.9):
            _enter("lp", "grip", t)

    elif ph == "grip":
        S["lg"] = S["c_lid"] - 0.004
        if o["lopen"] <= S["c_lid"] + 0.0012 and "lid_touch_t" not in S:
            S["lid_touch_t"] = t
        if (tau >= 0.55 and "lid_touch_t" in S and t - S["lid_touch_t"] >= 0.3) or tau >= 1.6:
            S["lid_ready"] = True
            _enter("lp", "ready", t)

    elif ph == "ready":
        settled = S["pp"] == "staged" and abs(o["thf"] - (_thr(o) - STAGE_MARGIN)) < 0.12
        if tau >= 0.1 and (settled or (S["pp"] == "staged" and tau > 3.0)):
            print("policy t=%6.2f  tools run behind their commands by %.3f s (lid) and %.3f s (pour)" %
                  (t, S.get("lag_l", 0.0), S.get("lag_p", 0.0)))
            S["lid_z_t0"] = t
            _enter("lp", "lift", t)

    elif ph == "lift":
        S["lc"][2] = z_g + LID_LIFT * _smooth((t - S["lid_z_t0"]) / 0.25)
        if o["ltool"][2] >= z_g + 0.011 or tau > 1.0:
            S["l_from"] = S["lc"].copy()
            _enter("lp", "away_move", t)

    elif ph == "away_move":
        S["lc"][2] = z_g + LID_LIFT * _smooth((t - S["lid_z_t0"]) / 0.25)
        S["lc"][1] = S["l_from"][1] + AWAY_DY * _smooth(tau / LID_T)
        if tau >= LID_T:
            _enter("lp", "away", t)

    elif ph == "away":
        if S["pp"] in ("stop", "retreat", "home_move", "untilt", "lower", "release", "leave", "done"):
            S["l_from"] = S["lc"].copy()
            # aim the lid, not the hand, at the dish: the lid may have shifted a little between the pads
            off = o["ltool"][:2] - o["lid"][:2]
            S["l_to"] = np.array([o["base"][0] + _clip(float(off[0]), -0.002, 0.002),
                                  o["base"][1] + _clip(float(off[1]), -0.004, 0.004), z_g + LID_HOVER])
            S["ret_u"] = 0.0
            _enter("lp", "return", t)

    elif ph == "return":
        u_next = min(1.0, S["ret_u"] + dt / LID_T)
        xy_next = S["l_from"][:2] + (S["l_to"][:2] - S["l_from"][:2]) * _smooth(u_next)
        s_next = float(xy_next[1] - yd)
        px = float(o["ptool"][0])
        flask_home = S["pp"] in ("home_move", "untilt", "lower", "release", "leave", "done")
        # gate 1: the lid hand may come alongside the pour hand only once that has backed out of its way;
        # gate 2: the lid itself (wider than the hand along X) may pass in front of it only once it is nearly back
        g1, g2 = xd + 0.075 + S.get("lean", 0.0), xd + 0.088 + S.get("lean", 0.0)
        blocked = (s_next < 0.135 and px < g1 and not flask_home) or \
                  (s_next < 0.060 and px < g2 and not flask_home)
        if flask_home or px >= g2:
            S["l_s_min"] = -1e9
        else:
            S["l_s_min"] = 0.060 if px >= g1 else 0.135     # also holds back the lead (see _action)
        if not blocked:
            S["ret_u"] = u_next
            S["lc"][0], S["lc"][1] = float(xy_next[0]), float(xy_next[1])
        z_hi = float(S["l_from"][2])
        S["lc"][2] = z_hi + (S["l_to"][2] - z_hi) * _smooth((S["ret_u"] - 0.7) / 0.3)
        if S["ret_u"] >= 1.0:
            S["corr_t"] = -1.0
            S["still_n"] = 0
            S["l_s_min"] = -1e9
            _enter("lp", "seat", t)

    elif ph == "seat":
        # come down as the lid centres itself over the base: full hover while more than 2 mm off,
        # just above the rim while 0.7..2 mm off, all the way once within 0.7 mm (the skirt must not rub)
        err = o["base"][:2] - o["lid"][:2]
        e0 = float(np.linalg.norm(err))
        v_lid = (o["lid"][:2] - S.get("lid_prev", o["lid"])[:2]) / dt
        e = max(e0, float(np.linalg.norm(err - 0.06 * v_lid)))      # where it will be in a moment counts too
        step = float(np.linalg.norm(o["ltool"][:2] - S.get("ltool_prev", o["ltool"])[:2]))
        S["still_n"] = S.get("still_n", 0) + 1 if step < 0.0001 else 0
        skirt_on = o["lid"][2] <= S["lid0"][2] + 0.0050      # skirt already well down around the base
        # trim the hand only once it has really come to rest (not at the turning point of an overshoot)
        if not skirt_on and S["still_n"] >= 4 and e0 > 0.0004 and t - S["corr_t"] >= 0.08:
            S["lc"][0] += 0.9 * float(err[0])
            S["lc"][1] += 0.9 * float(err[1])
            S["corr_t"] = t
            S["still_n"] = 0
        h_now = float(S["lc"][2]) - z_g
        if skirt_on or e < 0.0007:
            h_min = 0.0
        elif e < 0.0020:
            h_min = 0.0085
        else:
            h_min = LID_HOVER
        if tau > 2.0:
            h_min = 0.0
        if h_now > h_min:
            h_now = max(h_min, h_now - 0.09 * dt)
        elif h_now < h_min:
            h_now = min(h_min, h_now + 0.09 * dt)
        if h_now <= 1e-9:
            S["seat_done_t"] = S.get("seat_done_t", t)
            if t - S["seat_done_t"] > 0.3 and not o["seated"]:
                h_now = max(-0.0008, h_now - 0.01 * dt)      # press down a little further (pads stay off the bench)
            if (o["seated"] and t - S["seat_done_t"] >= 0.1) or t - S["seat_done_t"] > 1.2:
                print("policy t=%6.2f  lid back on (seated=%s); dish was open %.2f s" % (t, o["seated"], S["t_open"]))
                _enter("lp", "release", t)
        else:
            S.pop("seat_done_t", None)
        S["lc"][2] = z_g + h_now

    elif ph == "release":
        S["lg"] = 0.04
        if (tau >= 0.5 and o["lopen"] >= S["c_lid"] + 0.003) or tau >= 1.6:     # pads clear of the rim
            S["l_from"] = S["lc"].copy()
            S["l_to"] = np.array([S["lc"][0], S["lc"][1] + 0.16, 0.12])
            _enter("lp", "up", t)

    elif ph == "up":
        # straight up first, then aside (+Y), so the open pads never drag the lid
        S["lc"][2] = S["l_from"][2] + (S["l_to"][2] - S["l_from"][2]) * _smooth(tau / 0.9)
        S["lc"][1] = S["l_from"][1] + (S["l_to"][1] - S["l_from"][1]) * _smooth((tau - 0.45) / 0.9)
        if tau >= 1.45:
            _enter("lp", "done", t)


# ----------------------------------------------------------------------------- tracking lag
def _lag_update(o):
    """Measure, on the early free moves, how many seconds each tool runs behind its command."""
    dt = S["dt"]
    for arm, tool, cmd, phase, phases in (("l", "ltool", "lc", S["lp"], LID_LAG_FROM),
                                          ("p", "ptool", "pc", S["pp"], POUR_LAG_FROM)):
        prev = S.get("seen_" + arm)
        if prev is not None and phase in phases:
            v = (o[tool] - prev) / dt
            vv = float(np.dot(v, v))
            if vv > 0.03 ** 2:
                S["lag_num_" + arm] += float(np.dot(S[cmd] - o[tool], v))
                S["lag_den_" + arm] += vv
        S["seen_" + arm] = o[tool].copy()
        if S["lag_den_" + arm] > 0.05:
            lag = _clip(S["lag_num_" + arm] / S["lag_den_" + arm], 0.0, 0.25)
            S["lag_" + arm] = lag
            S["lead_" + arm] = min(LEAD_MAX_S, LEAD_GAIN * lag)


def _lead(arm, nom, on, z_up):
    """Command a little ahead along the wanted path, so that a lagging arm follows the path itself."""
    nom = np.array(nom, float)
    out = nom.copy()
    prev = S.get("nom_" + arm)
    L = S.get("lead_" + arm, 0.0)
    if prev is not None and on and L > 0.0:
        d = (nom - prev) / S["dt"] * L
        d[2] = max(0.0, float(d[2])) if z_up else 0.0     # never lead downwards
        n = float(np.linalg.norm(d))
        if n > LEAD_MAX_M:
            d *= LEAD_MAX_M / n
        out = nom + d
    S["nom_" + arm] = nom
    return out


# ----------------------------------------------------------------------------- entry point
def _action():
    q = _tilt_quat(S["th"])
    pp = _lead("p", S["pc"], S["pp"] in POUR_LEAD, False)
    lp = _lead("l", S["lc"], S["lp"] in LID_LEAD, S["lp"] in ("lift", "away_move"))
    # leading never carries a hand past a place it is still waiting to be let into
    if S["pp"] in ("advance", "pour"):
        pp[0] = max(float(pp[0]), min(float(S["pc"][0]), S.get("p_x_min", -1e9)))
    if S["lp"] == "return":
        lp[1] = max(float(lp[1]), min(float(S["lc"][1]), float(S["dish0"][1]) + S.get("l_s_min", -1e9)))
    return {"pour": {"pos": [float(v) for v in pp], "quat": [float(v) for v in q], "grip": float(S["pg"])},
            "lid": {"pos": [float(v) for v in lp], "quat": [float(v) for v in S["q0l"]], "grip": float(S["lg"])}}


def _act(obs):
    t = float(obs["t"])
    o = _read(obs)
    if "pp" not in S:
        _start(t, o)
    if not o["seated"]:
        S["t_open"] += S["dt"]
    _pour_fsm(t, o)
    _lid_fsm(t, o)
    _lag_update(o)
    S["ltool_prev"] = o["ltool"].copy()
    S["lid_prev"] = o["lid"].copy()
    if S["pp"] == "done" and S["lp"] == "done":
        if S["t_done"] > 1e8:
            S["t_done"] = t
        if t >= S["t_done"] + 0.4:
            return None
    a = _action()
    S["last_action"] = a
    return a


def act(obs):
    try:
        return _act(obs)
    except Exception as exc:  # never crash mid-episode: hold the last command instead
        if not S.get("err_printed"):
            S["err_printed"] = True
            print("policy error:", repr(exc))
        if S.get("last_action") is not None:
            return S["last_action"]
        return {"pour": {"pos": [float(v) for v in obs["arms"]["pour"]["tool_pos"]],
                         "quat": [float(v) for v in obs["arms"]["pour"]["tool_quat"]], "grip": 0.035},
                "lid": {"pos": [float(v) for v in obs["arms"]["lid"]["tool_pos"]],
                        "quat": [float(v) for v in obs["arms"]["lid"]["tool_quat"]], "grip": 0.04}}
