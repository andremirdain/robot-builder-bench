"""Pour one agar plate with two Panda arms (first-try track).

Plan, in order:
  1. `lid` arm steps aside (+Y) and, while it has nothing else to do, tests how the arm answers a
     sudden command (a 3 cm and a 2 cm step in free space): an arm that overshoots is driven more
     gently later.  `pour` arm grips the flask by its neck, lifts it and carries it, tipping it
     towards -X (to 45 deg only), to the pouring pose above the still closed dish, with the rim's
     lowest point 9.4 cm from the flame.
  2. PROBE: with the lid still on, the flask is tipped further, quickly at first and very slowly
     around the tilt at which the geometry of the flask says the agar reaches the rim, until the
     first trace of flow is seen in the observation.  That tilt is the threshold for this seed.
     The flask is tipped back 3 deg at once and pulled back about 8 cm (+X) to a waiting pose.
  3. `lid` arm comes back and grips the lid exactly as the example does.
  4. OPEN (the clock is running): lid straight up about 2 cm, then 13.5 cm to +Y; the flask moves
     in as soon as the lid hand is out of its way; closed-loop pour on the observed volumes; tip
     back; flask pulls back; lid returns, is lined up on the base and lowered.
  5. Lid arm lets go and rises; the flask is brought home, set down upright and released.

Everything that matters is gated on observations (tool poses, lid pose, flask tilt, volumes), and
every wait has a time-out that leads to a clean retreat rather than a dead end.
"""

import math

import numpy as np

S = {}

# ----------------------------------------------------------------------------- parameters
P = dict(
    # geometry of the pouring pose
    lip_dx=0.0155,        # lip target, +X of dish centre
    lip_dy=-0.012,        # lip target, Y offset from dish centre (towards the pour arm)
    lip_flame_max=0.094,  # keep the lip this close to the flame (rule: 0.10)
    gz_tilts=(45.0, 65.0, 80.0),       # tool height against flask tilt: high while the foot of the
    gz_heights=(0.195, 0.170, 0.135),  # flask hangs low, 13.5 cm for the pour itself
    stage_dx=0.080,       # waiting pose: at least this far back (+X) from the pouring pose
    lift=0.100,           # flask lift after grasp
    carry_tilt=45.0,      # tilt reached during the carry (no agar may leave before the lip is at the flame)
    hand_half_w=0.105, hand_half_t=0.0325,   # the hand as a box (brief)
    # probe schedule (deg, deg/s)
    probe_far=5.0, probe_fast=3.0, probe_mid=1.5, probe_slow=0.45, probe_late=1.0,
    probe_fast_before=26.0, probe_mid_before=8.5, probe_slow_before=3.0, probe_late_after=4.0,
    probe_t_max=39.5,     # no flow found by then: give up without opening the dish
    thr_geom_at=153.7, thr_geom=88.6, S_nom=18.5,
    phi_max=108.0,
    back_wait=3.0,        # waiting / carrying tilt = threshold - this
    # lid
    lid_park_dy=0.170, lid_out_dy=0.135,
    lid_lift_gate=0.019,  # the lid must be this far up before it moves sideways (fingers clear the base)
    lid_lift_hold=0.026, lid_hover=0.021,
    lid_T_lat=0.55, lid_T_ret=0.55,
    lid_clear_dy=0.115,   # lid this far out: the flask may come all the way in
    # pour controller
    E_target=23.0, E_ok=20.9, E_min=20.7, Q1=20.0, Q2=10.0, Kp=0.2, Kq=0.06, t_tail=0.08,
    r0=2.0, acc=24.0, hold=0.15, r_up=11.0, r_dn=4.0, max_excess=10.0, lead=2.0, cut_back=5.0,
    pre=0.25, r_app=10.0, trig=0.5,
    T_adv=0.45, T_retreat=0.40,
    open_budget=5.0, close_margin=0.35,
)

DT = 0.02


# ----------------------------------------------------------------------------- small helpers
def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def dsmooth(x):
    """d smooth / dx"""
    return 6.0 * x * (1.0 - x) if 0.0 < x < 1.0 else 0.0


def lerp(a, b, s):
    return a + (b - a) * s


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_tip(phi_deg, q0):
    """Start orientation rotated about bench Y so that a held flask tips towards -X by phi."""
    a = -math.radians(phi_deg)
    q = qmul(np.array([math.cos(a / 2.0), 0.0, math.sin(a / 2.0), 0.0]), q0)
    return q / np.linalg.norm(q)


def quat_x_axis(q):
    w, x, y, z = q
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def clipnorm(v, m):
    n = float(np.linalg.norm(v))
    return v if n <= m or n == 0.0 else v * (m / n)


def arr(x):
    return np.array(x, dtype=float)


def hand_ex(phi_deg):
    """Half-extent along bench X of the pour hand (as a box) when turned by phi about its axis."""
    a = math.radians(phi_deg)
    return P["hand_half_w"] * abs(math.cos(a)) + P["hand_half_t"] * abs(math.sin(a))


# ----------------------------------------------------------------------------- reset
def reset(info):
    S.clear()
    S["info"] = info
    lab = info["labware"]
    S["dt"] = float(info.get("control_dt_s", DT))
    S["c_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    S["c_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["skirt"] = float(lab["dish"]["lid_height_m"])
    S["r_in"] = float(lab["dish"]["inner_radius_m"])
    S["H"] = float(lab["flask"]["height_m"])
    S["r_neck"] = float(lab["flask"]["neck_outer_radius_m"])
    S["flame_r"] = float(info["numbers"]["flame_radius_m"])
    S["open_budget"] = min(P["open_budget"], float(info["numbers"]["max_open_s"]))
    S["t_limit"] = float(info.get("time_limit_s", 60.0))
    S["init"] = False


# ----------------------------------------------------------------------------- measurements
def measure(obs):
    m = {}
    m["t"] = float(obs["t"])
    ap, al = obs["arms"]["pour"], obs["arms"]["lid"]
    m["p_pos"], m["p_quat"], m["p_open"] = arr(ap["tool_pos"]), arr(ap["tool_quat"]), float(ap["opening"])
    m["l_pos"], m["l_quat"], m["l_open"] = arr(al["tool_pos"]), arr(al["tool_quat"]), float(al["opening"])
    ob = obs["objects"]
    m["base"], m["lid"] = arr(ob["dish_base"]["pos"]), arr(ob["dish_lid"]["pos"])
    m["flask"], m["f_up"] = arr(ob["flask"]["pos"]), arr(ob["flask"]["up"])
    m["flame"] = arr(ob["flame"])
    lq = obs["liquid"]
    m["dish_ml"], m["flask_ml"] = float(lq["dish_ml"]), float(lq["flask_ml"])
    m["spilled"], m["flow"] = float(lq["spilled_ml"]), float(lq["flow_ml_s"])
    m["seated"] = bool(obs["lid_seated"])
    u = m["f_up"]
    m["tilt"] = math.degrees(math.atan2(-u[0], u[2]))          # flask tilt towards -X, deg
    xa = quat_x_axis(m["p_quat"])
    m["hand_phi"] = math.degrees(math.atan2(xa[0], -xa[2]))    # hand rotation about its axis, deg
    n = arr([0.0, 0.0, -1.0]) + u[2] * u
    nn = float(np.linalg.norm(n))
    n = n / nn if nn > 1e-3 else arr([-1.0, 0.0, 0.0])
    m["lip"] = m["flask"] + S["H"] * u + S["r_neck"] * n       # lowest point of the rim
    return m


def first_call(m):
    S["init"] = True
    S["p0"], S["pq0"] = m["p_pos"].copy(), m["p_quat"].copy()
    S["l0"], S["lq0"] = m["l_pos"].copy(), m["l_quat"].copy()
    S["V0"] = m["flask_ml"]
    S["seat_off0"] = clipnorm(m["lid"][:2] - m["base"][:2], 0.0005)   # lid on base as found (centred)
    S["home"] = m["flask"].copy()            # flask origin at rest
    S["flame"] = m["flame"].copy()
    S["ps"], S["pt"] = "approach", m["t"]    # pour arm state, time the state began
    S["ls"], S["lt"] = "park", m["t"]        # lid arm state
    S["p_cmd"], S["phi"], S["p_grip"] = m["p_pos"].copy(), 0.0, 0.035
    S["l_cmd"], S["l_grip"] = m["l_pos"].copy(), 0.04
    S["c"] = np.zeros(3)                     # pour arm position trim
    S["lc"] = np.zeros(3)                    # lid arm position trim (xy only)
    S["delta"] = 0.0                         # hand angle minus flask tilt (deg)
    S["dx"] = 0.0                            # how far back (+X) of the pouring pose the flask is held
    S["stage_dx"] = P["stage_dx"]
    S["a_lip"] = 0.018                       # rim above the grip point along the flask axis
    S["tau_l"], S["tau_p"] = 0.0, 0.0        # how far (s) each hand trails a moving command
    S["ov"] = 0.0                            # overshoot of the arm's answer to a sudden command (fraction)
    S["k_lead"] = 0.8                        # share of the measured lag that fast moves are led by
    S["lag"] = {}
    S["abort"] = False
    S["thr"] = None
    S["staged_since"] = None
    S["go"] = None
    S["t_open"] = None
    S["Qf"] = 0.0
    S["pm"] = "idle"
    S["log"] = []
    # geometric guess of the threshold for this amount of agar
    S["thr_guess"] = P["thr_geom"] - (S["V0"] - P["thr_geom_at"]) / P["S_nom"]


def setp(state, m):
    S["log"].append((round(m["t"], 2), "pour", state))
    S["ps"], S["pt"] = state, m["t"]


def setl(state, m):
    S["log"].append((round(m["t"], 2), "lid", state))
    S["ls"], S["lt"] = state, m["t"]


def lag_reset(key, offset):
    S["lag"][key] = [0.0, 0.0, offset]


def lag_add(key, ref, actual, v_ref):
    """Least-squares estimate of (ref - actual) / v_ref over a move: the tracking time constant."""
    a = S["lag"][key]
    a[0] += ((ref - actual) - a[2]) * v_ref
    a[1] += v_ref * v_ref


def lag_get(key, extra=0.0):
    a = S["lag"].get(key)
    if a is None or a[1] <= 1e-9:
        return None
    return min(0.3, max(0.0, a[0] / a[1] + extra))


# ----------------------------------------------------------------------------- pouring pose geometry
def lip_target(m):
    d = m["base"][:2]
    L = d + arr([P["lip_dx"], P["lip_dy"]])
    f = S["flame"][:2]
    v = L - f
    n = float(np.linalg.norm(v))
    lim = min(P["lip_flame_max"], S["flame_r"] - 0.004)
    if n > lim:
        L = f + v * (lim / n)
    return L


def gz_of(th):
    return float(np.interp(th, P["gz_tilts"], P["gz_heights"]))


def g_off(th):
    a = math.radians(th)
    return S["a_lip"] * math.sin(a) + S["r_neck"] * math.cos(a)


def g_ff(L, th, dx=0.0):
    """Tool point that puts the rim's lowest point above L when the flask is tipped by th (deg)."""
    return arr([L[0] + g_off(th) + dx, L[1], gz_of(th)])


def trim_pour(m, L, dx, gain):
    """Slow integral trim so that the real lip sits above the target and the tool at its height."""
    e = arr([L[0] + dx - m["lip"][0], L[1] - m["lip"][1], gz_of(m["tilt"]) - m["p_pos"][2]])
    if float(np.linalg.norm(e)) < 0.03:
        S["c"] = clipnorm(S["c"] + gain * e, 0.03)


def lid_hand_edge_x(m):
    """+X face of the lid hand (as a box) when it is at the dish."""
    x = S["seat_tool"][0] if "seat_tool" in S else m["base"][0]
    return x + P["hand_half_t"]


def dx_needed(m, L, th, phi, margin):
    """Stage offset at which the pour hand is `margin` clear (in X) of the lid hand at the dish."""
    return margin + lid_hand_edge_x(m) - (L[0] + g_off(th) + S["c"][0] - hand_ex(phi))


# ----------------------------------------------------------------------------- pour arm
def pour_arm(m):
    t, st = m["t"], S["ps"]
    ts = t - S["pt"]
    dt = S["dt"]
    home = S["home"]
    z0 = S["p0"][2]
    if "E_base" in S:                                       # in the dish, or on its way there
        d0, f0, s0 = S["E_base"]                            # (counted from the moment the dish is opened)
        E = d0 + (f0 - m["flask_ml"]) - (m["spilled"] - s0)
    else:
        E = (S["V0"] - m["flask_ml"]) - m["spilled"]
    S["E"] = E
    S["Qf"] = 0.5 * S["Qf"] + 0.5 * m["flow"]
    flowing = (m["flow"] > 1e-4)                            # first trace of agar leaving the flask
    stopped = (m["flow"] < 0.2)                             # as good as stopped (mL/s)

    if st == "approach":
        tgt = arr([home[0], home[1], z0])
        S["p_cmd"] = lerp(S["p0"], tgt, smooth(ts / 1.2))
        if ts >= 1.45:
            setp("close", m)

    elif st == "close":
        c = S["c_pour"]
        if ts < 0.25:
            S["p_grip"] = lerp(0.035, c + 0.0015, ts / 0.25)
        else:
            S["p_grip"] = lerp(c + 0.0015, 0.0, min(1.0, (ts - 0.25) / 0.35))
        if ts >= 1.0:
            S["grasp_tool"] = S["p_cmd"].copy()
            S["z_rest"] = m["flask"][2]
            zg = float(np.dot(m["p_pos"] - m["flask"], m["f_up"]))
            if 0.14 < zg < S["H"]:
                S["a_lip"] = S["H"] - zg
            setp("lift", m)

    elif st == "lift":
        S["p_cmd"] = S["grasp_tool"] + arr([0, 0, P["lift"] * smooth(ts / 1.0)])
        if ts >= 1.15:
            if m["flask"][2] < S["z_rest"] + 0.5 * P["lift"]:
                S["abort"] = True                    # the flask did not come up: give up cleanly
                setp("release", m)
            elif S["ls"] != "parked":
                pass                                  # wait for the lid arm to be out of the way
            else:
                S["carry_from"] = S["p_cmd"].copy()
                setp("carry", m)

    elif st == "carry":
        s = smooth(ts / 2.6)
        L = lip_target(m)
        end = g_ff(L, P["carry_tilt"])
        S["p_cmd"] = lerp(S["carry_from"], end, s)
        S["phi"] = P["carry_tilt"] * s
        if flowing:
            probe_hit(m)
        elif ts >= 2.9:
            setp("probe", m)

    elif st == "probe":
        L = lip_target(m)
        th = m["tilt"]
        g = S["thr_guess"]
        if flowing or (S["V0"] - m["flask_ml"]) > 0.05:
            probe_hit(m)
        else:
            if th < g - P["probe_fast_before"]:
                rate = P["probe_far"]
            elif th < g - P["probe_mid_before"]:
                rate = P["probe_fast"]
            elif th < g - P["probe_slow_before"]:
                rate = P["probe_mid"]
            elif th < g + P["probe_late_after"]:
                rate = P["probe_slow"]
            else:
                rate = P["probe_late"]
            if S["phi"] - th < 20.0:                      # do not wind the command up if the hand stalls
                S["phi"] += rate * dt
            S["delta"] += 0.1 * ((S["phi"] - th) - S["delta"])
            trim_pour(m, L, 0.0, 0.06)
            S["p_cmd"] = g_ff(L, th) + S["c"]
            if S["phi"] > P["phi_max"] or t > P["probe_t_max"] * S["t_limit"] / 60.0:
                S["abort"] = True                         # no flow found: do not open the dish
                S["home_from"] = None
                setp("home1", m)

    elif st == "backoff":
        L = lip_target(m)
        goal = S["thr"] - P["back_wait"]
        S["th_t"] = max(goal, S["th_t"] - 14.0 * dt)
        if S["th_t"] <= goal + 1e-9:
            S["delta"] += 0.04 * (S["th_t"] - m["tilt"])  # tilt servo: the real flask tilt -> th_t
            S["delta"] = min(25.0, max(-10.0, S["delta"]))
        S["phi"] = S["th_t"] + S["delta"]
        S["p_cmd"] = g_ff(L, S["th_t"]) + S["c"]
        if (stopped or ts > 3.0) and m["tilt"] < S["thr"] - 1.5 and ts > 0.3:
            need = dx_needed(m, L, goal, goal + S["delta"], 0.032)
            S["stage_dx"] = min(0.14, max(P["stage_dx"], need))
            S["stage_x0"] = S["p_cmd"][0]
            lag_reset("p", S["p_cmd"][0] - m["p_pos"][0])
            setp("to_stage", m)

    elif st == "to_stage":
        L = lip_target(m)
        x = ts / 0.8
        S["dx"] = S["stage_dx"] * smooth(x)
        S["p_cmd"] = g_ff(L, S["th_t"], S["dx"]) + S["c"]
        lag_add("p", S["p_cmd"][0], m["p_pos"][0], S["stage_dx"] * dsmooth(x) / 0.8)
        if ts >= 0.9:
            tau = lag_get("p")
            S["tau_p"] = tau if tau is not None else 0.0
            S["staged_since"] = t
            setp("staged", m)

    elif st == "staged":
        L = lip_target(m)
        S["th_t"] = S["thr"] - P["back_wait"]
        S["delta"] += 0.04 * (S["th_t"] - m["tilt"])      # slow tilt servo: flask tilt -> th_t
        S["delta"] = min(25.0, max(-10.0, S["delta"]))
        S["phi"] = S["th_t"] + S["delta"]
        S["dx"] = S["stage_dx"]
        trim_pour(m, L, S["dx"], 0.05)
        S["p_cmd"] = g_ff(L, S["th_t"], S["dx"]) + S["c"]
        if S["abort"]:
            S["home_from"] = None
            setp("home1", m)
        elif S["go"] is not None:
            lid_dy = m["lid"][1] - S["seat_lid"][1]
            if lid_dy >= 0.025:
                S["adv_s"] = 0.0
                setp("advance", m)
            elif t - S["go"] > 1.6:
                S["abort"] = True                         # the lid never got out of the way
                S["home_from"] = None
                setp("home1", m)

    elif st == "advance":
        L = lip_target(m)
        lid_clear = (m["lid"][1] - S["seat_lid"][1]) >= P["lid_clear_dy"]
        # while the lid hand is still in the way, come no closer than 1.2 cm (in X) to it
        dx_min = 0.0 if lid_clear else max(0.0, dx_needed(m, L, S["th_t"], S["phi"], 0.012))
        s_next = min(1.0, S["adv_s"] + dt / P["T_adv"])
        v = 0.0
        if S["stage_dx"] * (1.0 - smooth(s_next)) >= dx_min:
            v = -S["stage_dx"] * dsmooth(s_next) / P["T_adv"]
            S["adv_s"] = s_next
        if S["adv_s"] >= 0.5:
            S["th_t"] = min(S["thr"] - 1.5, S["th_t"] + P["r_app"] * dt)
            S["phi"] = S["th_t"] + S["delta"]
        S["dx"] = S["stage_dx"] * (1.0 - smooth(S["adv_s"]))
        dx_cmd = max(dx_min, -0.004, S["dx"] + S["k_lead"] * S["tau_p"] * v)   # lead the command by the measured lag
        S["p_cmd"] = g_ff(L, S["th_t"], dx_cmd) + S["c"]
        if S["adv_s"] >= 1.0:
            S["pm"], S["pmt"] = "approach", t
            S["ncut"], S["Qref"], S["r0"], S["acc"] = 0, P["Q1"], P["r0"], P["acc"]
            S["goal_thr"] = S["thr"]
            setp("pourctl", m)
        elif ts > 2.5:
            S["abort"] = True
            setp("retreat", m)

    elif st == "pourctl":
        L = lip_target(m)
        pour_control(m, L, E)
        S["phi"] = S["th_t"] + S["delta"]
        S["dx"] = 0.0
        trim_pour(m, L, 0.0, 0.06)
        S["p_cmd"] = g_ff(L, S["th_t"]) + S["c"]
        if S["pm"] == "done":
            setp("retreat", m)

    elif st == "retreat":
        L = lip_target(m)
        if "dx0" not in S:
            S["dx0"] = S["dx"]
        x = ts / P["T_retreat"]
        S["dx"] = lerp(S["dx0"], S["stage_dx"], smooth(x))
        v = (S["stage_dx"] - S["dx0"]) * dsmooth(x) / P["T_retreat"]
        dx_cmd = min(S["stage_dx"] + 0.01, S["dx"] + S["k_lead"] * S["tau_p"] * v)
        S["phi"] = S["th_t"] + S["delta"]
        S["p_cmd"] = g_ff(L, S["th_t"], dx_cmd) + S["c"]
        if ts >= P["T_retreat"] + 0.3:
            S["home_from"] = None
            setp("home1", m)

    elif st == "home1":
        if S.get("home_from") is None:
            S["home_from"] = S["p_cmd"].copy()
            S["phi_from"] = S["phi"]
        tgt = arr([home[0] + 0.02, home[1], z0 + P["lift"]])
        S["p_cmd"] = lerp(S["home_from"], tgt, smooth(ts / 1.4))
        if ts >= 1.5:
            setp("home2", m)

    elif st == "home2":
        s = smooth(ts / 2.2)
        S["phi"] = S["phi_from"] * (1.0 - s)
        S["p_cmd"] = arr([home[0] + 0.02 * (1.0 - s), home[1], z0 + P["lift"]])
        if ts >= 2.6:
            S["z_low"] = z0 + P["lift"]
            setp("lower", m)

    elif st == "lower":
        gap = m["flask"][2] - S.get("z_rest", home[2])
        v = 0.08 if gap > 0.015 else 0.02
        zmin = (S["grasp_tool"][2] if "grasp_tool" in S else z0) - 0.004
        S["z_low"] = max(zmin, S["z_low"] - v * dt)
        S["p_cmd"] = arr([home[0], home[1], S["z_low"]])
        S["phi"] = 0.0
        at_rest = S["p_speed"] < 0.003
        if (gap < 0.0008 and at_rest) or (S["z_low"] <= zmin + 1e-9 and at_rest) or ts > 9.0:
            setp("release", m)

    elif st == "release":
        if ts > 0.2:
            S["p_grip"] = lerp(S["p_grip"], 0.035, 0.2)
        if ts >= 1.0:
            S["p_grip"] = 0.035
            S["out_from"] = S["p_cmd"].copy()
            setp("backout", m)

    elif st == "backout":
        S["p_cmd"] = S["out_from"] + arr([0.0, -0.10 * smooth(ts / 1.0), 0.0])
        if ts >= 1.2:
            setp("done", m)


def probe_hit(m):
    """First agar seen leaving the flask with the lid still on: note the tilt and tip back at once."""
    S["thr"] = m["tilt"]
    S["th_t"] = m["tilt"]
    if S["ps"] == "carry":            # flow much earlier than expected: hold the pose reached so far
        S["delta"] = S["phi"] - m["tilt"]
    S["log"].append((round(m["t"], 2), "threshold", round(m["tilt"], 2)))
    setp("backoff", m)


def setmode(mode, m, E):
    if mode != S["pm"]:
        S["log"].append((round(m["t"], 2), "mode", mode, round(E, 2), round(m["tilt"], 2)))
    S["pm"] = mode


def pour_control(m, L, E):
    """Tilt target for the pour itself.  Modes: approach -> rise -> track -> cut (-> approach) -> done."""
    t, dt = m["t"], S["dt"]
    th_m, Q, Qf = m["tilt"], m["flow"], S["Qf"]
    mode = S["pm"]
    lip_err = float(np.linalg.norm(m["lip"][:2] - L))
    lip_flame = float(np.linalg.norm(m["lip"][:2] - S["flame"][:2]))
    t_open = (t - S["t_open"]) if S["t_open"] is not None else (t - S["go"])
    tail = max(Qf, Q) * P["t_tail"]                           # what will still come out while tipping back
    # out of time: stop as soon as there is enough for full coverage, and in any case 0.28 s later
    forced = (t_open >= S["t_force"] and E >= P["E_min"]) or t_open >= S["t_force"] + 0.28

    too_far = mode in ("rise", "track") and lip_flame > S["flame_r"] - 0.0005
    if too_far and Q < 0.2 and E < 0.5:
        # nothing has left the flask yet: no need to tip back, just do not go on until the lip is back
        mode, too_far = "approach", False
        S["th_t"] = min(S["th_t"], S["goal_thr"] - P["pre"])
    if mode in ("approach", "rise", "track") and (E + tail >= P["E_target"] or forced or too_far):
        mode = "cut"
        S["ncut"] += 1
        S["th_stop"] = None
        S["t_cut"] = t

    rate = 0.0
    if mode == "approach":
        # come up to just under the threshold as the lip arrives over its target
        near = lip_err < 0.005
        goal = S["goal_thr"] - P["pre"] - min(1.25, 62.5 * max(0.0, lip_err - 0.005))
        S["th_t"] = min(max(goal, S["th_t"] - 20.0 * dt), S["th_t"] + P["r_app"] * dt)
        at_goal = near and S["th_t"] >= goal - 1e-6
        if at_goal:
            S["delta"] += 0.04 * (S["th_t"] - th_m)
            if "t_goal" not in S:
                S["t_goal"] = t
        else:
            S.pop("t_goal", None)
        late = (t - S["pmt"] > 0.7 and S["th_t"] >= goal - 1e-6 and lip_err < 0.012
                and lip_flame < S["flame_r"] - 0.002)
        calm = S["p_speed"] < 0.05                            # the lip has arrived, it is not swinging past
        if (at_goal and lip_err < 0.004 and calm) or Q > 1e-4 or (late and calm):
            mode = "rise"
            S["t_acc"] = None
            S.pop("t_goal", None)
        else:
            setmode(mode, m, E)
            return

    if mode == "rise":
        # through the threshold gently, then faster and faster until agar flows properly
        if S["th_t"] < S["goal_thr"] + P["hold"]:
            rate = S["r0"]
        else:
            if S["t_acc"] is None:
                S["t_acc"] = t
            rate = min(P["r_up"], S["r0"] + S["acc"] * (t - S["t_acc"]))
        if Qf >= P["trig"] * S["Qref"] or E >= 0.5 * P["E_target"]:
            mode = "track"
            S["Eref"] = E

    if mode == "track":
        # follow a ramp in poured volume
        S["Eref"] += S["Qref"] * dt
        rate = S["Qref"] / P["S_nom"] + P["Kp"] * (S["Eref"] - E) + P["Kq"] * (S["Qref"] - Qf)
        rate = max(-P["r_dn"], min(P["r_up"], rate))

    if mode == "cut":
        S["th_t"] = S["thr"] - P["cut_back"]
        t_in_cut = t - S["t_cut"]
        if t_in_cut > 0.5:                                    # still not back: tip further
            S["th_t"] = S["thr"] - P["cut_back"] - min(15.0, 30.0 * (t_in_cut - 0.5))
        stopped = Q < 0.2
        if stopped and S.get("th_stop") is None:
            S["th_stop"] = th_m
        if (stopped and (th_m < S["thr"] - 1.0 or t_in_cut > 0.8)) or t_in_cut > 1.5:
            can_resume = (E < P["E_ok"] and S["ncut"] < 4 and not forced
                          and t_open < S["t_force"] - 0.5 and not S["abort"])
            if can_resume:                                    # stopped short: top up, more gently
                mode = "approach"
                if E > 0.4 * P["E_target"]:
                    S["Qref"], S["r0"], S["acc"] = P["Q2"], 1.2, 6.0
                S["goal_thr"] = max(S["thr"], min(S["th_stop"], S["thr"] + 4.0))
                S["th_t"] = th_m
                S["pmt"] = t
            else:
                mode = "done"
        setmode(mode, m, E)
        return

    S["th_t"] += rate * dt
    S["th_t"] = min(S["th_t"], S["thr"] + P["max_excess"], th_m + P["lead"], P["phi_max"] - S["delta"])
    setmode(mode, m, E)


# ----------------------------------------------------------------------------- lid arm
def lid_arm(m):
    t, st = m["t"], S["ls"]
    ts = t - S["lt"]
    dt = S["dt"]
    l0 = S["l0"]

    if st == "park":
        if "l" not in S["lag"]:
            lag_reset("l", S["l_cmd"][1] - m["l_pos"][1])
        x = ts / 1.2
        S["l_cmd"] = l0 + arr([0.0, P["lid_park_dy"] * smooth(x), 0.0])
        lag_add("l", S["l_cmd"][1], m["l_pos"][1], P["lid_park_dy"] * dsmooth(x) / 1.2)
        if (ts >= 1.3 and m["l_pos"][1] > l0[1] + P["lid_park_dy"] - 0.01) or ts > 3.0:
            tau = lag_get("l")
            S["tau_l"] = tau if tau is not None else 0.0
            S["park_cmd"] = S["l_cmd"].copy()
            setl("sysid", m)

    elif st == "sysid":
        # Nothing to do for this arm for a while, and nothing near it: see how the arm answers a
        # sudden command (3 cm sideways, then 2 cm down).  An arm that overshoots must not be led.
        base = S["park_cmd"]
        if ts < 0.3:
            S["l_cmd"] = base.copy()
            S["sid_ymax"], S["sid_zmin"] = m["l_pos"][1], m["l_pos"][2]
        elif ts < 1.2:
            S["l_cmd"] = base + arr([0.0, 0.03, 0.0])
            S["sid_ymax"] = max(S["sid_ymax"], m["l_pos"][1])
            S["sid_yend"] = m["l_pos"][1]                   # where it ends up
            S["sid_zmin"] = m["l_pos"][2]
        elif ts < 2.1:
            S["l_cmd"] = base + arr([0.0, 0.03, -0.02])
            S["sid_zmin"] = min(S["sid_zmin"], m["l_pos"][2])
            S["sid_zend"] = m["l_pos"][2]
        else:
            s = smooth((ts - 2.1) / 0.5)
            S["l_cmd"] = base + arr([0.0, 0.03 * (1.0 - s), -0.02 * (1.0 - s)])
            if ts >= 2.7:
                # how far beyond its resting place the hand swung, as a fraction of the step
                ov = max((S["sid_ymax"] - S["sid_yend"]) / 0.03, (S["sid_zend"] - S["sid_zmin"]) / 0.02, 0.0)
                S["ov"] = min(1.0, ov)
                S["k_lead"] = 0.8 if ov < 0.015 else (0.4 if ov < 0.04 else 0.0)
                S["log"].append((round(t, 2), "overshoot", round(ov, 3), "tau_l", round(S["tau_l"], 3)))
                S["l_cmd"] = base.copy()
                setl("parked", m)

    elif st == "parked":
        if S["abort"]:
            setl("done", m)
        elif S["ps"] == "staged" and S["staged_since"] is not None and t - S["staged_since"] > 0.1:
            S["hover_from"] = S["l_cmd"].copy()
            setl("hover", m)

    elif st == "hover":
        tgt = arr([m["lid"][0], m["lid"][1], l0[2]])
        S["l_cmd"] = lerp(S["hover_from"], tgt, smooth(ts / 1.0))
        if ts >= 1.0:
            trim_lid_xy(m, m["lid"][:2], 0.08)
        exy = float(np.linalg.norm(m["lid"][:2] - m["l_pos"][:2]))
        if (ts >= 1.3 and exy < 0.002 and S["l_speed"] < 0.01) or ts >= 2.6:
            S["hover_z"] = l0[2]
            setl("descend", m)

    elif st == "descend":
        zd = m["lid"][2] + 0.6 * S["skirt"]                  # pads around the lid's skirt
        z = lerp(S["hover_z"], zd, smooth(ts / 1.2))
        if ts >= 1.2:
            trim_lid_xy(m, m["lid"][:2], 0.08)
        S["l_cmd"] = arr([m["lid"][0], m["lid"][1], z])
        exy = float(np.linalg.norm(m["lid"][:2] - m["l_pos"][:2]))
        if (ts >= 1.6 and exy < 0.001 and S["l_speed"] < 0.003) or ts >= 3.2:
            S["grasp_cmd"] = S["l_cmd"].copy()
            setl("grip", m)

    elif st == "grip":
        g = S["c_lid"] - 0.004
        S["l_grip"] = lerp(0.04, g, min(1.0, ts / 0.3))
        S["l_cmd"] = S["grasp_cmd"].copy()
        if ts >= 0.8:
            S["seat_lid"] = m["lid"].copy()                 # lid pose while seated and gripped
            S["seat_off"] = S["seat_off0"].copy()
            S["seat_tool"] = m["l_pos"].copy()
            setl("ready", m)

    elif st == "ready":
        S["l_cmd"] = S["grasp_cmd"].copy()
        if S["abort"]:
            setl("release", m)
        elif S["ps"] == "staged" and ts > 0.15 and t - S["staged_since"] > 0.5:
            S["go"] = t
            S["E_base"] = (m["dish_ml"], m["flask_ml"], m["spilled"])
            S["t_force"] = S["open_budget"] - 1.3 - P["close_margin"]
            S["zc"] = 0.0
            setl("lift", m)

    elif st == "lift":
        # ask for a little more than needed so that a lagging hand gets the lid up sooner
        S["zc"] = min(P["lid_lift_hold"] + 0.012, S["zc"] + 0.30 * dt)
        S["l_cmd"] = S["grasp_cmd"] + arr([0.0, 0.0, S["zc"]])
        up = m["lid"][2] - S["seat_lid"][2]
        if up >= P["lid_lift_gate"]:
            S["t_out"] = t
            lag_reset("lo", S["l_cmd"][1] - m["l_pos"][1])
            setl("out", m)
        elif ts > 0.9:
            S["abort"] = True                               # the lid did not follow the hand
            if m["seated"] and up < 0.001:
                setl("release", m)                          # it stayed on the dish: just let go and leave
            else:
                S["ret_to_xy"] = S["grasp_cmd"][:2].copy()  # it is in the hand: put it back
                S["al_c"] = np.zeros(2)
                S["seat_tries"] = 2
                S["seat_from_z"] = S["l_cmd"][2]
                S.pop("seat_t2", None)
                setl("seat", m)

    elif st == "out":
        x = ts / P["lid_T_lat"]
        v_ref = P["lid_out_dy"] * dsmooth(x) / P["lid_T_lat"]
        y_ref = S["grasp_cmd"][1] + P["lid_out_dy"] * smooth(x)
        y_cmd = min(y_ref + S["k_lead"] * S["tau_l"] * v_ref, S["grasp_cmd"][1] + P["lid_out_dy"] + 0.01)
        S["l_cmd"] = arr([S["grasp_cmd"][0], y_cmd, S["grasp_cmd"][2] + P["lid_lift_hold"]])
        lag_add("lo", y_ref, m["l_pos"][1], v_ref)
        lid_out_timing(m)
        if ts >= P["lid_T_lat"]:
            tau = lag_get("lo", S["k_lead"] * S["tau_l"])    # lag behind the reference, plus the lead that was applied
            if tau is not None:
                S["tau_l"] = tau
            setl("hold", m)

    elif st == "hold":
        S["l_cmd"] = S["grasp_cmd"] + arr([0.0, P["lid_out_dy"], P["lid_lift_hold"]])
        lid_out_timing(m)
        S["in_hand"] = m["lid"][:2] - m["l_pos"][:2]
        pour_clear = False
        if S["ps"] == "retreat":
            gap_x = (m["p_pos"][0] - hand_ex(m["hand_phi"])) - lid_hand_edge_x(m)
            pour_clear = gap_x >= -0.015                    # the flask is leaving and nearly out of the way
        elif S["ps"] in ("home1", "home2", "lower", "release", "backout", "done"):
            pour_clear = True
        if pour_clear:
            S["ret_from"] = S["l_cmd"].copy()
            S["ret_to_xy"] = lid_return_xy(m)
            setl("return", m)

    elif st == "return":
        x = ts / P["lid_T_ret"]
        xy = lerp(S["ret_from"][:2], S["ret_to_xy"], smooth(x))
        v = (S["ret_to_xy"] - S["ret_from"][:2]) * (dsmooth(x) / P["lid_T_ret"])
        xy = xy + 1.125 * S["k_lead"] * S["tau_l"] * v       # lead the command by the measured lag
        z = lerp(S["ret_from"][2], S["grasp_cmd"][2] + P["lid_hover"], smooth(ts / 0.3))
        S["l_cmd"] = arr([xy[0], xy[1], z])
        if ts >= P["lid_T_ret"]:
            S["al_c"] = np.zeros(2)
            S["seat_tries"] = 0
            setl("align", m)

    elif st == "align":
        e, boost = lid_align(m)
        if S["ov"] >= 0.015:
            boost = boost * 0.0
        xy = S["ret_to_xy"] + S["al_c"] + boost
        S["l_cmd"] = arr([xy[0], xy[1], S["grasp_cmd"][2] + P["lid_hover"]])
        calm = S["l_speed"] < 0.012                         # not just passing through
        if (e < 0.00045 and calm and ts >= 0.04) or (e < 0.001 and calm and ts > 0.5) or ts > 1.2:
            S["seat_from_z"] = S["l_cmd"][2]
            S.pop("seat_t2", None)
            setl("seat", m)

    elif st == "seat":
        e, boost = lid_align(m)
        xy = S["ret_to_xy"] + S["al_c"]
        up = m["lid"][2] - S["seat_lid"][2]
        if S["ov"] < 0.015:
            z = lerp(S["seat_from_z"], S["grasp_cmd"][2], smooth(ts / 0.12))
            t_fin = ts
        else:
            # an arm that overshoots: come down in two steps, so that the fingertips cannot dip into the bench
            if "seat_t2" not in S:
                z = lerp(S["seat_from_z"], S["grasp_cmd"][2] + 0.005, smooth(ts / 0.15))
                if up < 0.0075 or ts > 0.5:
                    S["seat_t2"], S["seat_z2"] = t, z
                t_fin = 0.0
            else:
                t_fin = t - S["seat_t2"]
                z = lerp(S["seat_z2"], S["grasp_cmd"][2], smooth(t_fin / 0.2))
        S["l_cmd"] = arr([xy[0], xy[1], z])
        down = up < 0.0006
        still = abs(S["lid_vz"]) < 0.004                    # the lid has stopped moving down
        if m["seated"] and t_fin > 0.2 and (down or still):
            setl("release", m)
        elif (not m["seated"]) and t_fin > 0.25 and still and up > 0.003:
            if S["seat_tries"] < 2:
                S["seat_tries"] += 1                        # resting on the rim: lift and line up again
                setl("align", m)
            else:
                setl("release", m)
        elif ts > 3.0:
            setl("release", m)

    elif st == "release":
        S["l_grip"] = lerp(S["l_grip"], 0.04, 0.25)
        if ts >= 0.6:
            S["l_grip"] = 0.04
            S["rise_from"] = S["l_cmd"].copy()
            setl("rise", m)

    elif st == "rise":
        S["l_cmd"] = S["rise_from"] + arr([0.0, 0.0, (l0[2] - S["rise_from"][2]) * smooth(ts / 1.0)])
        if ts >= 1.1:
            setl("done", m)


def lid_out_timing(m):
    """Once the lid has got out of the way, work out how long the way back will take."""
    dy = m["lid"][1] - S["seat_lid"][1]
    if dy >= P["lid_out_dy"] - 0.008 and "t_out_meas" not in S:
        S["t_out_meas"] = m["t"] - S["t_out"]
        t_close = max(0.30 + max(0.55, S["t_out_meas"]) + 0.40, 0.65 + 4.5 * S["tau_l"])
        if S["ov"] >= 0.015:
            t_close += 0.25 + 3.0 * S["tau_l"]              # an arm that swings needs longer to put the lid back
        S["t_force"] = S["open_budget"] - t_close - P["close_margin"]


def lid_align(m):
    """Fine servo of the held lid onto the base: returns the error and a proportional push."""
    want = m["base"][:2] + S["seat_off"]
    e = want - m["lid"][:2]
    en = float(np.linalg.norm(e))
    if en < 0.002 and S["l_speed"] < 0.004:                 # integrate only when the hand is at rest
        S["al_c"] = clipnorm(S["al_c"] + 0.10 * e, 0.002)
    return en, clipnorm(e, 0.004)


def trim_lid_xy(m, want_xy, gain):
    e = want_xy - m["l_pos"][:2]
    if float(np.linalg.norm(e)) < 0.006 and S["l_speed"] < 0.006:
        c = clipnorm(S["lc"][:2] + gain * e, 0.004)
        S["lc"][0], S["lc"][1] = c[0], c[1]


def lid_return_xy(m):
    """Where the hand has to be to hold the lid centred over the base again."""
    want_lid = m["base"][:2] + S["seat_off"]
    tool_xy = want_lid - S["in_hand"]
    # the hand should only have to move a few mm from where it gripped: anything else is a bad reading
    d = clipnorm(tool_xy - S["seat_tool"][:2], 0.004)
    return S["seat_tool"][:2] + d


# ----------------------------------------------------------------------------- act
def act(obs):
    if "info" not in S:
        raise RuntimeError("reset(info) was not called")
    m = measure(obs)
    if not S["init"]:
        first_call(m)
    t = m["t"]

    if S["go"] is not None and S["t_open"] is None and not m["seated"]:
        S["t_open"] = t                                    # the dish has just been opened
    if S["t_open"] is not None and "t_closed" not in S and m["seated"] and S["ls"] in ("seat", "release", "rise", "done"):
        S["t_closed"] = t
        S["log"].append((round(t, 2), "closed after", round(t - S["t_open"], 2)))

    S["l_speed"] = float(np.linalg.norm(m["l_pos"] - S.get("l_prev", m["l_pos"]))) / S["dt"]
    S["l_prev"] = m["l_pos"].copy()
    S["p_speed"] = float(np.linalg.norm(m["p_pos"] - S.get("p_prev", m["p_pos"]))) / S["dt"]
    S["p_prev"] = m["p_pos"].copy()
    S["lid_vz"] = float(m["lid"][2] - S.get("lid_prev_z", m["lid"][2])) / S["dt"]
    S["lid_prev_z"] = float(m["lid"][2])

    pour_arm(m)
    lid_arm(m)

    if S["ps"] == "done" and S["ls"] == "done":
        return None

    pq = quat_tip(S["phi"], S["pq0"])
    return {
        "pour": {"pos": [float(v) for v in S["p_cmd"]], "quat": [float(v) for v in pq], "grip": float(S["p_grip"])},
        "lid": {"pos": [float(v) for v in (S["l_cmd"] + S["lc"])], "quat": [float(v) for v in S["lq0"]],
                "grip": float(S["l_grip"])},
    }
