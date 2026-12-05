"""Pour one agar plate with two Panda arms (first-try track: written without a single practice run).

Plan
----
pour arm   grasp the flask by its neck, lift it, carry it upright to the pouring place (lip over the
           dish, 9.3 cm from the flame), and with the dish STILL CLOSED roll the hand slowly (the
           flask tips towards -X, pivoting about its lip) until the very first agar leaves the rim.
           That tells us the tilt at which this flask starts to flow, at the cost of a few drops.
           Tilt back 6 degrees, step 8 cm away from the dish.
lid arm    waits to the side meanwhile, then takes the lid (the example's grasp).
open       lid up 2.3 cm and 15 cm aside (towards its own arm); the flask comes in, goes straight to
           just under the known tilt, creeps until agar flows, regulates the flow on `flow_ml_s`,
           stops on the amount that has left the flask (`flask_ml`), tilts back and steps away; the
           lid comes straight back, is lined up on the base as observed, and is seated.
           About 3.6 s open if the arms trail their commands by 0.1 s.
finish     flask upright again, back on its place, both grippers off, both hands clear.

Everything that matters is closed on the observation: the tilt and the lip are those of the flask as
observed (not of the hand), the amount is the one the simulator reports, the arms wait for each
other on observed positions rather than on a clock.
"""
import math

import numpy as np

S = {}

# ------------------------------------------------------------------ numbers I chose
TARGET_ML = 23.0        # in the dish; 21 mL is needed for full coverage, 25 mL is the limit
MIN_OK_ML = 21.3        # what I settle for when time is running out
MIN_COVER_ML = 20.9     # the least that still covers the floor (97% needs a little over 20 mL)
Q_HIGH = 21.0           # mL/s while there is still a lot to pour
Q_LOW = 9.0             # mL/s for the last few mL
FLOW_EPS = 0.02         # mL/s: below this "nothing flows"
LIP_FLOOR = 0.127       # lowest height of the lip above the bench (the rolled hand must clear the bench)
POUR_DX = 0.013         # lip this far short of the dish centre (on the flask's side)
POUR_DY = -0.016        # and this far towards the pour arm
FLAME_MAX = 0.093       # keep the lip within this distance of the flame (rule: 0.10)
PARK_DY = 0.19          # lid hand waits here (beside the dish, towards its own arm) while the flask seeks
PARK_Z = 0.08
AWAY_DY = 0.15          # lid held here while the dish is open
SIDE_DY = 0.13          # the lid hand stays at least this far aside while the flask is at the dish
Z_UP = 0.036            # tool height of the lid hand while the lid is off: pads 11 mm above the base's rim
BACK_DEG = 6.0          # tilt held below the first-flow tilt while waiting
HAND_HALF_W = 0.105     # half width of a hand along its tool y axis
HAND_HALF_T = 0.0325    # half thickness along its tool x axis
BASE_TOP = 0.0142       # height of the dish base
PAD_BELOW = 0.011       # the lid hand's pads hang this far below its tool point


# ------------------------------------------------------------------ small maths
def q2m(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def m2q(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q, float)
    return q / np.linalg.norm(q)


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def smooth_lead(tau, seconds, lead=0.08):
    """smoothstep(tau/seconds) plus `lead` seconds of its own speed: the tool trails a moving command
    by about 0.1 s, this makes up for most of it. Ends exactly at 1 (the speed is zero there)."""
    x = min(1.0, max(0.0, tau / seconds))
    return 3 * x * x - 2 * x * x * x + lead * 6.0 * x * (1.0 - x) / seconds


def clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def glide(a, b, tau, seconds):
    return a + (b - a) * smooth(tau / seconds)


def toward(x, v, target, vmax, amax, dt):
    """One step of a speed- and acceleration-limited move of x towards target. Returns (x, v)."""
    d = target - x
    if abs(d) < 1e-5 and abs(v) < amax * dt * 1.5:
        return target, 0.0
    vdes = math.copysign(min(vmax, math.sqrt(2.0 * amax * abs(d))), d)
    v = v + clip(vdes - v, -amax * dt, amax * dt)
    step = v * dt
    if (d > 0 and step > d) or (d < 0 and step < d):
        return target, 0.0
    return x + step, v


# ------------------------------------------------------------------ geometry of the held flask
def lip_height(th_deg):
    """Height of the lip above the bench for a flask tilted by th_deg about its lip.

    Keeps the lowest edge of the flask's base 5 cm above the bench while it is nearly upright (it is
    then over the dish), 2.2 cm once it is tilted, and never lets the rolled hand near the bench."""
    th = math.radians(max(0.0, th_deg))
    if th_deg <= 20.0:
        c = 0.05
    elif th_deg >= 40.0:
        c = 0.022
    else:
        c = 0.05 - 0.028 * (th_deg - 20.0) / 20.0
    return max(LIP_FLOOR, c + S["H"] * math.cos(th) + (S["Rb"] - S["r"]) * math.sin(th))


def stage_x(th_deg):
    """Where the lip waits (x) while the lid hand is over the dish, flask tilted by th_deg."""
    th = math.radians(th_deg)
    pe = HAND_HALF_W * abs(math.cos(th)) + HAND_HALF_T * abs(math.sin(th))   # reach of the rolled palm in x
    tx = S["r"] * math.cos(th) + 0.0183 * math.sin(th)                        # tool point ahead of the lip
    return S["dish0"][0] + HAND_HALF_T + max(0.05, 0.035 + pe - tx)


def seek_rate(th_deg):
    """Tilt speed (deg/s) of the first, exploring tilt: slow where a flask this full can start to run."""
    if th_deg < 45.0:
        return 22.0
    if th_deg < 62.0:
        return 10.0
    if th_deg < 76.0:
        return 5.0
    return 2.0


def flask_tool_pose(th_deg, lip):
    """Tool pose of the pour hand that puts the held flask at tilt th_deg (mouth towards -X) with its
    lip at `lip`, using the grasp as it is observed now (S['a_t'], S['c_t'])."""
    th = math.radians(th_deg)
    R0 = S["R0"]
    v = R0 @ S["a_t"]
    tilt0 = math.atan2(-v[0], v[2])
    R = roty(tilt0 - th) @ R0
    n = np.array([-math.cos(th), 0.0, -math.sin(th)])
    T = np.asarray(lip, float) - R @ (S["c_t"] + S["H"] * S["a_t"]) - S["r"] * n
    return T, R


def pour_quat(R):
    q = m2q(R)
    if float(np.dot(q, S["pq_prev"])) < 0.0:
        q = -q
    S["pq_prev"] = q
    return q


# ------------------------------------------------------------------ reset / first step
def reset(info):
    S.clear()
    S["dt"] = float(info.get("control_dt_s", 0.02))
    arms = info["arms"]
    S["c_pour"] = float(arms["pour"]["grip_at_contact_m"])
    S["c_lid"] = float(arms["lid"]["grip_at_contact_m"])
    lab = info["labware"]
    S["skirt"] = float(lab["dish"]["lid_height_m"])
    S["r_dish"] = float(lab["dish"]["inner_radius_m"])
    S["H"] = float(lab["flask"]["height_m"])
    S["r"] = float(lab["flask"]["neck_inner_radius_m"])
    S["Rb"] = float(lab["flask"]["base_radius_m"])
    num = info.get("numbers", {})
    S["max_spill"] = float(num.get("max_spill_ml", 3.0))
    S["max_open"] = float(num.get("max_open_s", 5.0))


def _defaults():
    S.setdefault("dt", 0.02)
    S.setdefault("c_pour", 0.0096)
    S.setdefault("c_lid", 0.0338)
    S.setdefault("skirt", 0.0075)
    S.setdefault("r_dish", 0.0426)
    S.setdefault("H", 0.18)
    S.setdefault("r", 0.0152)
    S.setdefault("Rb", 0.0525)
    S.setdefault("max_spill", 3.0)
    S.setdefault("max_open", 5.0)


def _init(obs):
    _defaults()
    o = obs["objects"]
    t = float(obs["t"])
    S["flask0"] = np.array(o["flask"]["pos"], float)
    S["dish0"] = np.array(o["dish_base"]["pos"], float)
    S["lid0"] = np.array(o["dish_lid"]["pos"], float)
    S["flame"] = np.array(o["flame"], float)
    S["seat_off"] = S["lid0"] - S["dish0"]
    pa, la = obs["arms"]["pour"], obs["arms"]["lid"]
    S["p_start"] = np.array(pa["tool_pos"], float)
    S["p_q0"] = np.array(pa["tool_quat"], float)
    S["pq_prev"] = S["p_q0"].copy()
    S["R0"] = q2m(S["p_q0"])
    S["l_start"] = np.array(la["tool_pos"], float)
    S["l_q0"] = np.array(la["tool_quat"], float)

    S["y_pour"] = S["dish0"][1] + POUR_DY
    dyf = S["y_pour"] - S["flame"][1]
    lim = S["flame"][0] + math.sqrt(max(FLAME_MAX ** 2 - dyf ** 2, 0.05 ** 2))
    S["x_pour"] = min(S["dish0"][0] + POUR_DX, lim)
    S["L_home"] = np.array([S["flask0"][0] - S["r"], S["flask0"][1], S["flask0"][2] + S["H"]])

    S["p_grasp"] = np.array([S["flask0"][0], S["flask0"][1], S["p_start"][2]])
    S["l_park"] = np.array([S["dish0"][0], S["dish0"][1] + PARK_DY, PARK_Z])
    S["z_g"] = S["lid0"][2] + 0.6 * S["skirt"] + 0.001      # the example's grasp height, 1 mm higher
    S["a_t"] = np.array([-1.0, 0.0, 0.0])
    S["c_t"] = np.array([S["p_start"][2] - S["flask0"][2], 0.0, 0.0])
    S["a_t0"], S["c_t0"] = S["a_t"].copy(), S["c_t"].copy()

    S["pstate"], S["pt0"] = "APPROACH", t
    S["lstate"], S["lt0"] = "PARK", t
    S["p_cmd"] = {"pos": S["p_start"].copy(), "quat": S["p_q0"].copy(), "grip": 0.035}
    S["l_cmd"] = {"pos": S["l_start"].copy(), "quat": S["l_q0"].copy(), "grip": 0.04}
    S["th_cmd"] = 0.0
    S["L_cmd"] = S["L_home"].copy()
    S["Lx_v"] = 0.0
    S["holding"] = False
    S["lost"] = False
    S["open_t0"] = None
    S["t_clear"] = None
    S["pour_over"] = False
    S["no_pour"] = False
    S["aim_bad"] = False
    S["slowed"] = False
    S["lid_clear"] = True
    S["lid_trim_z"] = 0.0
    S["lid_xy_i"] = np.zeros(2)
    S["lid_off"] = np.zeros(2)
    S["lid_en_prev"] = 1.0
    S["topups"] = 0
    S["hist"] = []
    S["stable_n"] = 0
    S["open_prev"] = None
    S["l_stable_n"] = 0
    S["l_open_prev"] = None
    S["x_stage"] = S["dish0"][0] + 0.0925
    S["th_hold"] = 0.0
    S["back_rate"] = 60.0
    S["w_last"] = 0.0
    S["init"] = True


# ------------------------------------------------------------------ what the observation says
def _sense(obs):
    o = obs["objects"]
    m = {}
    m["t"] = float(obs["t"])
    pa, la = obs["arms"]["pour"], obs["arms"]["lid"]
    m["pT"] = np.array(pa["tool_pos"], float)
    m["pR"] = q2m(pa["tool_quat"])
    m["p_open"] = float(pa["opening"])
    m["lT"] = np.array(la["tool_pos"], float)
    m["l_open"] = float(la["opening"])
    m["B"] = np.array(o["flask"]["pos"], float)
    a = np.array(o["flask"]["up"], float)
    m["a"] = a / max(np.linalg.norm(a), 1e-9)
    m["th"] = math.degrees(math.atan2(-m["a"][0], m["a"][2]))
    th = math.radians(m["th"])
    n = np.array([-math.cos(th), 0.0, -math.sin(th)])
    m["lip"] = m["B"] + S["H"] * m["a"] + S["r"] * n
    m["dish"] = np.array(o["dish_base"]["pos"], float)
    m["lid"] = np.array(o["dish_lid"]["pos"], float)
    liq = obs["liquid"]
    m["dish_ml"] = float(liq["dish_ml"])
    m["flask_ml"] = float(liq["flask_ml"])
    m["spilled"] = float(liq["spilled_ml"])
    m["flow"] = float(liq["flow_ml_s"])
    m["seated"] = bool(obs.get("lid_seated", False))
    m["lid_dy"] = m["lT"][1] - S["dish0"][1]
    m["seat"] = m["dish"] + S["seat_off"]
    return m


def _update_grasp(m, alpha):
    """Follow the flask in the hand: its axis and the centre of its foot, in the tool frame."""
    a_meas = m["pR"].T @ m["a"]
    c_meas = m["pR"].T @ (m["B"] - m["pT"])
    ang = math.degrees(math.acos(clip(float(a_meas @ S["a_t0"]), -1.0, 1.0)))
    off = float(np.linalg.norm(c_meas - S["c_t0"]))
    if ang > 40.0 or off > 0.05:
        S["lost"] = True
        return
    a = S["a_t"] + alpha * (a_meas - S["a_t"])
    S["a_t"] = a / np.linalg.norm(a)
    S["c_t"] = S["c_t"] + alpha * (c_meas - S["c_t"])


def _deadlines():
    """(soft, hard) seconds after opening by which the pour must stop, from how long the lid took to
    get out of the way: it will take about as long to come back."""
    t_away = S["t_clear"] if S["t_clear"] is not None else 0.62
    t_close = clip(2.8 * t_away - 0.46, 1.0, 2.6)        # from stopping the pour to a seated lid
    hard = clip(S["max_open"] - 0.12 - t_close, 2.3, 3.75)
    return hard - 0.25, hard


def _lag_est():
    """Rough time the arms trail their commands, judged from how long the lid took to get aside."""
    t_away = S["t_clear"] if S["t_clear"] is not None else 0.62
    return clip((t_away - 0.38) / 2.6, 0.05, 0.25)


# ------------------------------------------------------------------ the pour arm
def _pset(state, m):
    S["pstate"], S["pt0"] = state, m["t"]


def _flask_action(grip):
    T, R = flask_tool_pose(S["th_cmd"], S["L_cmd"])
    S["p_cmd"] = {"pos": T, "quat": pour_quat(R), "grip": grip}
    return S["p_cmd"]


def _start_pour(m, th_app, q_hi):
    S["w_last"] = 0.0
    S["flow_seen"] = False
    S["th_noflow"] = m["th"]
    S["th_app"] = th_app
    S["hist"] = []
    S["q_hi"] = q_hi
    _pset("POUR", m)


def _pour_arm(m):
    t, dt = m["t"], S["dt"]
    st = S["pstate"]
    tau = t - S["pt0"]
    g_open = 0.035
    g_close = 0.0
    flowing = m["flow"] > FLOW_EPS

    if st in ("LIFT", "CARRY", "SEEK", "BACKOFF", "RETREAT1", "WAIT_LID", "ADVANCE", "POUR", "STOP",
              "RETREAT2", "HOLD_AFTER", "RETURN", "LOWER"):
        _update_grasp(m, 0.08)
        if S["lost"]:
            _pset("LOST", m)
            st = "LOST"
            tau = 0.0

    if st == "APPROACH":
        pos = glide(S["p_start"], S["p_grasp"], tau, 1.4)
        S["p_cmd"] = {"pos": pos, "quat": S["p_q0"], "grip": g_open}
        if tau >= 1.5 and (np.linalg.norm(m["pT"] - S["p_grasp"]) < 0.0015 or tau > 2.4):
            S["stable_n"], S["open_prev"] = 0, None
            _pset("CLOSE", m)
        return S["p_cmd"]

    if st == "CLOSE":
        S["p_cmd"] = {"pos": S["p_grasp"], "quat": S["p_q0"], "grip": g_close}
        if S["open_prev"] is not None and abs(m["p_open"] - S["open_prev"]) < 2e-5:
            S["stable_n"] += 1
        else:
            S["stable_n"] = 0
        S["open_prev"] = m["p_open"]
        if (tau >= 0.6 and S["stable_n"] >= 6) or tau > 2.5:
            if m["p_open"] < 0.4 * S["c_pour"]:
                # closed on nothing: do not go on
                S["no_pour"] = True
                S["leave_from"] = S["p_grasp"].copy()
                S["leave_quat"] = S["p_q0"].copy()
                S["rel_pose"] = {"pos": S["p_grasp"].copy(), "quat": S["p_q0"].copy()}
                _pset("RELEASE", m)
            else:
                a_meas = m["pR"].T @ m["a"]
                S["a_t"] = a_meas / np.linalg.norm(a_meas)
                S["c_t"] = m["pR"].T @ (m["B"] - m["pT"])
                S["a_t0"], S["c_t0"] = S["a_t"].copy(), S["c_t"].copy()
                S["th_cmd"] = 0.0
                S["L_lift0"] = m["lip"].copy()
                S["L_cmd"] = m["lip"].copy()
                S["holding"] = True
                _pset("LIFT", m)
        return S["p_cmd"]

    if st == "LIFT":
        z1 = lip_height(0.0)
        S["L_cmd"] = np.array([S["L_lift0"][0], S["L_lift0"][1], glide(S["L_lift0"][2], z1, tau, 1.1)])
        if tau >= 1.15 and (S["lstate"] == "PARKED" or tau > 4.0):
            S["L_carry0"] = S["L_cmd"].copy()
            _pset("CARRY", m)
        return _flask_action(g_close)

    if st == "CARRY":
        goal = np.array([S["x_pour"], S["y_pour"], lip_height(0.0)])
        S["L_cmd"] = glide(S["L_carry0"], goal, tau, 1.8)
        if tau >= 2.0:
            S["V0"] = m["flask_ml"]
            S["th_noflow"] = None
            _pset("SEEK", m)
        return _flask_action(g_close)

    if st == "SEEK":
        leaked = S["V0"] - m["flask_ml"]
        if flowing or leaked > 0.02:
            S["th_det"] = m["th"]
            S["th_lo"] = S["th_noflow"] if S["th_noflow"] is not None else m["th"] - 0.5
            S["th_lo"] = min(S["th_lo"], m["th"])
            S["th_hold"] = max(0.0, S["th_lo"] - BACK_DEG)
            S["th_cmd"] = min(S["th_cmd"], m["th"])
            _pset("BACKOFF", m)
            st = "BACKOFF"
            tau = 0.0
        else:
            S["th_noflow"] = m["th"]
            ramp = min(1.0, tau / 0.3)
            S["th_cmd"] += seek_rate(S["th_cmd"]) * ramp * dt
            S["L_cmd"] = np.array([S["x_pour"], S["y_pour"], lip_height(S["th_cmd"])])
            if S["th_cmd"] >= 116.0 or t > 38.0:
                # nothing came out: give up the pour, keep every other rule
                S["no_pour"] = True
                S["th_hold"] = S["th_cmd"]
                S["ret_th0"], S["ret_L0"] = S["th_cmd"], S["L_cmd"].copy()
                _pset("RETURN", m)
            return _flask_action(g_close)

    if st == "BACKOFF":
        if flowing and S["th_cmd"] <= S["th_hold"] + 0.01:
            S["th_hold"] = max(0.0, S["th_hold"] - 45.0 * dt)       # still dripping: go further back
        S["th_cmd"] = max(S["th_hold"], S["th_cmd"] - 45.0 * dt)
        S["L_cmd"] = np.array([S["x_pour"], S["y_pour"], lip_height(S["th_cmd"])])
        if (not flowing) and m["th"] <= S["th_hold"] + 1.5 and tau > 0.2:
            S["x_stage"] = stage_x(S["th_hold"])
            S["Lx_v"] = 0.0
            _pset("RETREAT1", m)
        return _flask_action(g_close)

    if st == "RETREAT1":
        x, S["Lx_v"] = toward(S["L_cmd"][0], S["Lx_v"], S["x_stage"], 0.15, 1.0, dt)
        S["L_cmd"] = np.array([x, S["y_pour"], lip_height(S["th_cmd"])])
        if x == S["x_stage"] and (m["lip"][0] >= S["x_stage"] - 0.004 or tau > 3.0):
            _pset("WAIT_LID", m)
        return _flask_action(g_close)

    if st == "WAIT_LID":
        if S["no_pour"] or tau > 12.0:
            S["no_pour"] = True
            _pset("HOLD_AFTER", m)
        return _flask_action(g_close)

    if st == "ADVANCE":
        soft, hard = _deadlines()
        if S["no_pour"]:
            # the lid did not come off: step back and wait
            x, S["Lx_v"] = toward(S["L_cmd"][0], S["Lx_v"], S["x_stage"], 0.3, 4.0, dt)
            S["th_cmd"] = max(min(S["th_cmd"], S["th_hold"]), S["th_cmd"] - 30.0 * dt)
            S["L_cmd"] = np.array([x, S["y_pour"], lip_height(S["th_cmd"])])
            if x == S["x_stage"]:
                _pset("HOLD_AFTER", m)
            return _flask_action(g_close)
        x_mid = min(S["x_stage"], S["x_pour"] + 0.045)
        if m["lid_dy"] < 0.04:
            xt = S["x_stage"]
        elif m["lid_dy"] < 0.112:
            xt = x_mid
        else:
            xt = S["x_pour"]
        x, S["Lx_v"] = toward(S["L_cmd"][0], S["Lx_v"], xt, 0.40, 5.0, dt)
        if xt != S["x_stage"]:
            th_goal = S["th_lo"] - (0.4 if m["lip"][0] <= S["x_pour"] + 0.015 else 1.2)
            if S["th_cmd"] < th_goal:
                S["th_cmd"] = min(th_goal, S["th_cmd"] + 14.0 * dt)
        S["L_cmd"] = np.array([x, S["y_pour"], lip_height(S["th_cmd"])])
        if x == S["x_pour"] and m["lip"][0] <= S["x_pour"] + 0.005 and m["lid_dy"] >= 0.12:
            _start_pour(m, S["th_lo"] - 0.15, Q_HIGH)
        elif flowing:
            # agar already moving (should not happen): go to the pouring place and treat it as the pour
            S["L_cmd"] = np.array([S["x_pour"], S["y_pour"], lip_height(S["th_cmd"])])
            _start_pour(m, S["th_lo"] - 0.15, Q_HIGH)
            S["th_noflow"] = m["th"] - 0.3
        elif t - S["open_t0"] > hard:
            S["th_c"] = S["th_lo"]
            S["zero_n"] = 0
            S["back_rate"] = 60.0
            _pset("STOP", m)
        return _flask_action(g_close)

    if st == "POUR":
        soft, hard = _deadlines()
        tau_open = t - S["open_t0"]
        poured = S["Vm0"] - m["flask_ml"]
        spill_m = m["spilled"] - S["spill_m0"]
        gain = m["dish_ml"] - S["dish_m0"]
        proj = S["dish_m0"] + poured - spill_m          # in the dish once everything in the air has landed
        target = TARGET_ML if tau_open < soft else (MIN_OK_ML if tau_open < hard else MIN_COVER_ML)
        rem = target - proj
        Q = m["flow"]
        D = 0.05
        if not S["flow_seen"]:
            if flowing or poured > S["poured_seen"] + 0.02:
                S["flow_seen"] = True
                S["th_c"] = min(S["th_noflow"], m["th"] - 0.05)
            else:
                S["th_noflow"] = m["th"]
                if S["th_cmd"] < S["th_app"]:
                    S["th_cmd"] = min(S["th_app"], S["th_cmd"] + 15.0 * dt)
                else:
                    S["th_cmd"] += (6.0 if S["th_cmd"] < S["th_app"] + 3.0 else 9.0) * dt
        if S["flow_seen"]:
            if Q <= FLOW_EPS:
                # it stopped by itself: the threshold is above where we are; creep on
                S["th_c"] = max(S["th_c"], m["th"] - 0.05)
                S["th_cmd"] += 5.0 * dt
            else:
                D = max(m["th"] - S["th_c"], 0.05)
                q_star = Q_LOW + (S["q_hi"] - Q_LOW) * clip((rem - 2.0) / 4.0, 0.0, 1.0)
                q_star = min(q_star, S["q_hi"])
                ksec = Q / D
                w_des = D * (q_star / max(Q, 0.08 * q_star) - 1.0) / 0.25
                w_cap = clip(40.0 / max(ksec, 0.05), 4.0, 25.0)
                w = clip(w_des, -30.0, w_cap)
                # more tilt but no more flow: the neck is running full; do not tilt further
                S["hist"].append((t, D, Q))
                while S["hist"] and S["hist"][0][0] < t - 0.2:
                    S["hist"].pop(0)
                t_old, d_old, q_old = S["hist"][0]
                if D - d_old > 1.0 and Q > 2.0 and (Q - q_old) < 0.1 * ksec * (D - d_old):
                    w = min(w, 0.0)
                    S["q_hi"] = min(S["q_hi"], max(Q, 6.0))
                S["w_last"] = w
                S["th_cmd"] += w * dt
        S["th_cmd"] = min(S["th_cmd"], 122.0)
        if S["flow_seen"]:
            S["th_cmd"] = min(S["th_cmd"], S["th_c"] + 24.0)
        S["th_cmd"] = clip(S["th_cmd"], m["th"] - 5.0, m["th"] + 5.0)
        S["L_cmd"] = np.array([S["x_pour"], S["y_pour"], lip_height(S["th_cmd"])])

        # what still leaves the flask once I decide to stop: the arm reacts late, and the flask has
        # to come back by D degrees (faster when D is large)
        rate_back = clip(60.0 + 4.0 * (D - 5.0), 60.0, 110.0)
        t_back = D / rate_back
        lag = _lag_est()
        t_tail = (0.02 + 0.55 * t_back + lag * (1.0 - math.exp(-t_back / lag))
                  + max(0.0, S["w_last"]) * lag / rate_back)
        hard = hard - max(0.0, t_back - 0.07)
        budget = S["max_spill"] - S["spill_m0"] - 0.6
        if spill_m > 0.3 and not S["slowed"]:
            S["slowed"] = True                         # part of the stream is missing: pour more gently
            S["q_hi"] = max(6.0, 0.55 * S["q_hi"])
        stop = False
        if S["flow_seen"] and rem - Q * t_tail <= 0.0:
            stop = True
        if m["dish_ml"] >= TARGET_ML + 0.6:
            stop = True
        if spill_m > 0.4 and gain < 0.5 * spill_m:
            S["aim_bad"] = True                        # the stream is not landing in the dish at all
            stop = True
        if spill_m > max(0.8, budget):
            S["aim_bad"] = True
            stop = True
        if tau_open > hard:
            # out of time. Stopping short of a covered floor loses the plate for certain, so if the
            # little that is missing will be in within a quarter of a second, take it; otherwise stop.
            need = MIN_COVER_ML - proj - Q * t_tail
            if (not S["flow_seen"]) or Q <= 1.0 or need / Q > hard + 0.25 - tau_open:
                stop = True
        if stop:
            if not S["flow_seen"]:
                S["th_c"] = S["th_lo"]
            S["zero_n"] = 0
            S["back_rate"] = rate_back
            _pset("STOP", m)
        return _flask_action(g_close)

    if st == "STOP":
        soft, hard = _deadlines()
        tau_open = t - S["open_t0"]
        S["th_cmd"] = min(S["th_cmd"], max(S["th_c"] - 8.0, S["th_cmd"] - S["back_rate"] * dt))
        S["L_cmd"] = np.array([S["x_pour"], S["y_pour"], lip_height(S["th_cmd"])])
        S["zero_n"] = 0 if flowing else S["zero_n"] + 1
        if S["zero_n"] >= 2 or tau > 1.2:
            poured = S["Vm0"] - m["flask_ml"]
            spill_m = m["spilled"] - S["spill_m0"]
            proj = S["dish_m0"] + poured - spill_m
            if (proj < MIN_OK_ML and tau_open < soft - 0.5 and S["topups"] < 2 and not S["aim_bad"]
                    and S["zero_n"] >= 2):
                S["topups"] += 1
                S["poured_seen"] = poured
                _start_pour(m, S["th_c"] - 0.4, Q_LOW)
            else:
                S["pour_over"] = True
                S["Lx_v"] = 0.0
                _pset("RETREAT2", m)
        return _flask_action(g_close)

    if st == "RETREAT2":
        x, S["Lx_v"] = toward(S["L_cmd"][0], S["Lx_v"], S["x_stage"], 0.40, 5.0, dt)
        S["th_cmd"] = min(S["th_cmd"], max(S["th_c"] - 8.0, S["th_cmd"] - S["back_rate"] * dt))
        S["L_cmd"] = np.array([x, S["y_pour"], lip_height(S["th_cmd"])])
        if x == S["x_stage"] and (m["lip"][0] >= S["x_stage"] - 0.005 or tau > 2.0):
            _pset("HOLD_AFTER", m)
        return _flask_action(g_close)

    if st == "HOLD_AFTER":
        # wait until the lid hand has left the dish, then take the flask home
        if (S["lid_clear"] and tau > 0.2) or tau > 9.0:
            S["ret_th0"], S["ret_L0"] = S["th_cmd"], S["L_cmd"].copy()
            _pset("RETURN", m)
        return _flask_action(g_close)

    if st == "RETURN":
        dur = max(2.2, S["ret_th0"] / 32.0)
        s = smooth(tau / dur)
        S["th_cmd"] = S["ret_th0"] * (1.0 - s)
        x = S["ret_L0"][0] + (S["L_home"][0] - S["ret_L0"][0]) * s
        y = S["ret_L0"][1] + (S["L_home"][1] - S["ret_L0"][1]) * s
        S["L_cmd"] = np.array([x, y, lip_height(S["th_cmd"])])
        if tau >= dur + 0.3:
            S["low_z0"] = S["L_cmd"][2]
            _pset("LOWER", m)
        return _flask_action(g_close)

    if st == "LOWER":
        z_soft = S["L_home"][2] + 0.004
        if tau <= 1.3:
            z = glide(S["low_z0"], z_soft, tau, 1.3)
        else:
            z = max(S["L_home"][2] + 0.0003, z_soft - 0.006 * (tau - 1.3))
        S["th_cmd"] = 0.0
        S["L_cmd"] = np.array([S["L_home"][0], S["L_home"][1], z])
        act_ = _flask_action(g_close)
        down = m["B"][2] <= S["flask0"][2] + 0.0012
        if tau > 1.3 and (down or (z <= S["L_home"][2] + 0.0004 and tau > 2.4)):
            S["rel_pose"] = {"pos": np.array(act_["pos"], float), "quat": np.array(act_["quat"], float)}
            S["leave_from"] = S["rel_pose"]["pos"].copy()
            S["leave_quat"] = S["rel_pose"]["quat"].copy()
            _pset("RELEASE", m)
        return act_

    if st == "RELEASE":
        S["holding"] = False
        S["p_cmd"] = {"pos": S["rel_pose"]["pos"], "quat": S["rel_pose"]["quat"], "grip": g_open}
        if (tau >= 0.5 and m["p_open"] >= 0.03) or tau > 1.5:
            _pset("LEAVE", m)
        return S["p_cmd"]

    if st == "LEAVE":
        quat = S["leave_quat"]
        zt = q2m(quat)[:, 2]                      # back out along the hand's own axis
        pos = S["leave_from"] - zt * 0.10 * smooth(tau / 1.3)
        S["p_cmd"] = {"pos": pos, "quat": quat, "grip": g_open}
        if tau >= 1.6:
            _pset("DONE", m)
        return S["p_cmd"]

    if st == "LOST":
        # the flask is not where the hand should hold it: stop everything, keep still
        S["no_pour"] = True
        S["pour_over"] = True
        if tau > 3.0:
            _pset("DONE", m)
        return S["p_cmd"]

    return S["p_cmd"]                              # DONE


# ------------------------------------------------------------------ the lid arm
def _lset(state, m):
    S["lstate"], S["lt0"] = state, m["t"]


def _lid_side_limit(m):
    """How far aside (dy from the dish) the lid hand must stay, given where the flask and the pour
    hand are right now. None: it may come all the way."""
    if not S["holding"]:
        return None
    lipx = m["lip"][0]
    edge = S["dish0"][0] + HAND_HALF_T
    if lipx < edge + 0.012 or m["pT"][0] < edge + 0.03:
        return SIDE_DY                            # neck or fingertips are where the lid hand would be
    if lipx < S["x_stage"] - 0.02:
        return 0.04                               # the two palms would pass too close
    return None


def _lid_arm(m):
    t, dt = m["t"], S["dt"]
    st = S["lstate"]
    tau = t - S["lt0"]
    q = S["l_q0"]
    g_open = 0.04
    g_hold = S["c_lid"] - 0.004
    over = np.array([S["lid0"][0], S["lid0"][1], 0.06])
    down = np.array([S["lid0"][0], S["lid0"][1], S["z_g"]])
    lifted = m["lid"][2] - m["seat"][2]
    pads_clear = m["lT"][2] - PAD_BELOW >= BASE_TOP + 0.002       # pads above the rim of the base

    def out(pos, grip):
        S["l_cmd"] = {"pos": np.array(pos, float), "quat": q, "grip": grip}
        return S["l_cmd"]

    if st == "PARK":
        pos = glide(S["l_start"], S["l_park"], tau, 1.4)
        if tau >= 1.5 and m["lid_dy"] >= PARK_DY - 0.02:
            _lset("PARKED", m)
        return out(pos, g_open)

    if st == "PARKED":
        if S["pstate"] in ("RETREAT1", "WAIT_LID") and not S["no_pour"]:
            S["lid_clear"] = False
            _lset("OVER", m)
        elif S["pstate"] == "DONE":
            _lset("DONE", m)
        return out(S["l_park"], g_open)

    if st == "OVER":
        s = smooth(tau / 1.2)
        pos = S["l_park"] + (over - S["l_park"]) * s
        lim = _lid_side_limit(m)
        if lim is not None and pos[1] < S["lid0"][1] + lim:
            pos[1] = S["lid0"][1] + lim
            if s < 1.0:
                S["lt0"] += dt                    # hold the profile where it is
        elif tau >= 1.3 and (np.linalg.norm(m["lT"][:2] - over[:2]) < 0.001 or tau > 2.2):
            S["lid_trim_z"] = 0.0
            _lset("DOWN", m)
        if S["no_pour"]:
            S["repark_from"] = pos.copy()
            _lset("REPARK", m)
        return out(pos, g_open)

    if st == "DOWN":
        pos = glide(over, down, tau, 1.0)
        if tau > 1.1:
            # the pads hang 11 mm below the tool point: never sag towards the bench
            err = S["z_g"] - m["lT"][2]
            if err > 0.0003:
                S["lid_trim_z"] = min(0.002, S["lid_trim_z"] + 0.15 * err)
            pos = pos + np.array([0.0, 0.0, S["lid_trim_z"]])
            if abs(err) < 0.0007 or tau > 1.7:
                S["l_stable_n"], S["l_open_prev"] = 0, None
                _lset("GRIP", m)
        return out(pos, g_open)

    if st == "GRIP":
        pos = down + np.array([0.0, 0.0, S["lid_trim_z"]])
        if S["l_open_prev"] is not None and abs(m["l_open"] - S["l_open_prev"]) < 2e-5:
            S["l_stable_n"] += 1
        else:
            S["l_stable_n"] = 0
        S["l_open_prev"] = m["l_open"]
        closed_on_it = m["l_open"] <= S["c_lid"] + 0.001 and S["l_stable_n"] >= 5
        if (tau >= 0.5 and closed_on_it) or tau > 1.5:
            _lset("READY", m)
        return out(pos, g_hold)

    if st == "READY":
        pos = down + np.array([0.0, 0.0, S["lid_trim_z"]])
        if S["no_pour"] or S["pstate"] != "WAIT_LID":
            if S["no_pour"] or tau > 6.0:
                S["rel_xy"] = np.array([S["lid0"][0], S["lid0"][1]])
                _lset("RELEASE", m)
        elif tau >= 0.15 and t - S["pt0"] >= 0.3:
            # open: from here the 5 s count
            S["open_t0"] = t
            S["Vm0"] = m["flask_ml"]
            S["spill_m0"] = m["spilled"]
            S["dish_m0"] = m["dish_ml"]
            S["poured_seen"] = 0.0
            S["Lx_v"] = 0.0
            S["away_t"] = None
            S["t_clear"] = None
            S["pstate"], S["pt0"] = "ADVANCE", t
            _lset("AWAY", m)
        return out(pos, g_hold)

    if st == "AWAY":
        z0 = S["z_g"] + S["lid_trim_z"]
        z = glide(z0, Z_UP, tau, 0.2)
        tau_open = t - S["open_t0"]
        # sideways only once the lid is off the base AND the pads are above the base's rim
        if S["away_t"] is None and lifted >= 0.009 and pads_clear:
            S["away_t"] = t
        y = S["lid0"][1]
        if S["away_t"] is not None:
            y = S["lid0"][1] + AWAY_DY * smooth_lead(t - S["away_t"], 0.45)
            S["lid_off"] += 0.2 * ((m["lid"][:2] - m["lT"][:2]) - S["lid_off"])
            if S["t_clear"] is None and m["lid_dy"] >= SIDE_DY:
                S["t_clear"] = tau_open
        elif tau > 0.7:
            hand_up = m["lT"][2] - z0
            if (hand_up > 0.012 and lifted < 0.4 * hand_up) or tau > 1.6:
                # the hand went up and the lid did not follow: no pour, put things back
                S["no_pour"] = True
                S["seat_z"] = z
                _lset("SEAT", m)
                return out([S["lid0"][0], y, z], g_hold)
        soft, hard = _deadlines()
        if S["away_t"] is not None and (S["pour_over"] or S["pstate"] == "STOP" or S["no_pour"]
                                        or tau_open > hard + 0.6):
            S["back_from"] = np.array([S["lid0"][0], y])
            S["lid_xy_i"] = np.zeros(2)
            S["lid_en_prev"] = 1.0
            _lset("BACK", m)
        return out([S["lid0"][0], y, z], g_hold)

    if st == "BACK":
        goal = m["seat"][:2] - S["lid_off"]
        s = smooth(tau / 0.5)
        xy = S["back_from"] + (goal - S["back_from"]) * smooth_lead(tau, 0.5)
        # never come back into the flask: wait at the side until it has stepped away
        lim = _lid_side_limit(m)
        if lim is not None and xy[1] < S["lid0"][1] + lim:
            xy[1] = S["lid0"][1] + lim
            if s < 1.0:
                S["lt0"] += dt                    # hold the profile where it is
        err = m["seat"][:2] - m["lid"][:2]
        en = float(np.linalg.norm(err))
        prev = S["lid_en_prev"]
        S["lid_en_prev"] = en
        settled = abs(en - prev) < 5e-5
        if s >= 1.0 and lim is None:
            if settled and en > 0.0004:
                # the hand has stopped and the lid is still off its seat: move it by what is missing
                S["lid_xy_i"] = np.clip(S["lid_xy_i"] + 0.8 * err, -0.005, 0.005)
            xy = xy + S["lid_xy_i"]
            if (en < 0.002 and en <= prev) or en < 0.0006 or tau > 1.8:
                S["seat_z"] = Z_UP
                _lset("SEAT", m)
        return out([xy[0], xy[1], Z_UP], g_hold)

    if st == "SEAT":
        z_end = S["z_g"] + S["lid_trim_z"]
        err = m["seat"][:2] - m["lid"][:2]
        en = float(np.linalg.norm(err))
        prev = S["lid_en_prev"]
        S["lid_en_prev"] = en
        settled = abs(en - prev) < 5e-5
        plain = S["away_t"] is None                           # the lid never left its seat
        # do not set a pad or the skirt on the rim: wait above the base until the lid is over its seat
        z_hover = BASE_TOP + 0.003 + PAD_BELOW
        hover = (not plain) and S["seat_z"] >= z_hover - 1e-9 and en > 0.0007 and tau < 1.5
        if hover and settled:
            S["lid_xy_i"] = np.clip(S["lid_xy_i"] + 0.8 * err, -0.005, 0.005)
        z_floor = z_hover if hover else z_end
        S["seat_z"] = max(z_floor, z_end, S["seat_z"] - 0.11 * dt)
        if plain:
            xy = np.array([S["lid0"][0], S["lid0"][1]])
        else:
            xy = m["seat"][:2] - S["lid_off"] + S["lid_xy_i"]
        if (m["seated"] and lifted < 0.0008) or (S["seat_z"] <= z_end and tau > 0.6) or tau > 2.2:
            S["rel_xy"] = np.array(xy, float)
            _lset("RELEASE", m)
        return out([xy[0], xy[1], S["seat_z"]], g_hold)

    if st == "RELEASE":
        xy = S["rel_xy"]
        z = S["z_g"] + S["lid_trim_z"]
        if (tau >= 0.35 and m["l_open"] >= S["c_lid"] + 0.004) or tau > 1.2:
            S["raise_from"] = np.array([xy[0], xy[1], z])
            _lset("RAISE", m)
        return out([xy[0], xy[1], z], g_open)

    if st == "RAISE":
        top = np.array([S["raise_from"][0], S["raise_from"][1], PARK_Z])
        pos = glide(S["raise_from"], top, tau, 0.7)
        if tau >= 0.75:
            S["repark_from"] = top
            _lset("REPARK", m)
        return out(pos, g_open)

    if st == "REPARK":
        pos = glide(S["repark_from"], S["l_park"], tau, 1.2)
        if m["lid_dy"] >= 0.07:
            S["lid_clear"] = True
        if tau >= 1.4:
            S["lid_clear"] = True
            _lset("DONE", m)
        return out(pos, g_open)

    return out(S["l_park"], g_open)                # DONE


# ------------------------------------------------------------------ entry point
def _fmt(cmd):
    return {"pos": [float(v) for v in cmd["pos"]], "quat": [float(v) for v in cmd["quat"]],
            "grip": float(cmd["grip"])}


def act(obs):
    if "init" not in S:
        _init(obs)
    m = _sense(obs)
    pc = _pour_arm(m)
    lc = _lid_arm(m)
    if S["pstate"] == "DONE" and S["lstate"] == "DONE":
        return None
    return {"pour": _fmt(pc), "lid": _fmt(lc)}
