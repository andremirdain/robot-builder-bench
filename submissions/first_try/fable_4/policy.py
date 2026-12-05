"""Pour one agar plate with two arms (first-try track).

Plan, in the order things happen
--------------------------------
1.  `lid` hand steps aside (+Y) so the flask can be brought over the closed dish.
2.  `pour` hand takes the flask by the neck, lifts it and carries it to the pouring place: the
    flask's pouring lip a little to the flask side of the dish centre, well inside 10 cm of the flame.
3.  Rehearsal over the CLOSED dish: the flask is tipped slowly (rolling the wrist, mouth towards the
    flame) until the very first agar leaves it, and is tipped back at once.  That costs a drop and
    tells the policy the tilt at which this flask, with this much agar, starts to pour, and how
    sharply the flow answers to tilt.  Nothing about the liquid has to be assumed beforehand.
4.  The flask backs off (still tipped to just under that tilt), the `lid` hand comes back and takes
    the lid.
5.  Open: lid up and aside (+Y), flask in, tip to the known tilt, regulate the flow on
    `flow_ml_s`, stop so that what has left the flask (minus anything spilled) ends at ~22.8 mL,
    tip back, flask out, lid back on.  Every hand-over is gated on what is observed, not on time.
6.  Lid released, flask set upright on the bench and released, both hands withdraw.

Everything that touches glass is steered on the observed poses (flask lip, lid against base),
not on where the hands are assumed to be.
"""

import math

import numpy as np

S = {}

# ----------------------------------------------------------------------------- tunables
LIP_DX = 0.010        # lip target: this far to the flask side (+X) of the dish centre
LIP_MAX_FLAME = 0.091  # never aim the lip further than this from the flame (rule: 0.10)
Z_POUR = 0.135        # height of the grip point when the flask lies near horizontal
HAND_HALF_WIDE = 0.105   # the hand: 21 cm wide along the fingers' closing axis ...
HAND_HALF_THICK = 0.0325  # ... and 6.5 cm thick
WAIT_CLEAR = 0.035    # gap kept between the two hands (as boxes) while the lid hand works at the dish
PASS_CLEAR = 0.010    # gap that must remain while the lid hand is still on its way out
WRIST_CLEAR = 0.028   # ... and while the lid arm's wrist is still beside the flask
PARK_DY = 0.20        # lid hand, first stand-by (while the flask is tipped over the closed dish)
AWAY_DY = 0.145       # lid held this far aside (+Y) while pouring
LID_LIFT = 0.018      # lid carried this high above its seat
GRASP_FRAC = 0.85     # tool point this fraction of the lid skirt above the lid underside
TARGET_ML = 22.8      # wanted in the dish (21 mL needed to cover the floor, 25 mL is the limit)
F_STAR = 18.0         # wanted flow while pouring, mL/s
F_MIN = 6.0           # flow at the very end of the pour
T_TAPER = 0.35        # s; flow wanted = what is still missing / T_TAPER, between F_MIN and F_STAR
T_C = 0.25            # s; closing time of the flow loop
G_GEO = 18.5          # mL per degree: how fast this flask's capacity below the lip shrinks near 89 deg
W_FWD = 12.0          # deg/s, fastest tipping while pouring
W_REV = 15.0          # deg/s, fastest tipping back inside the flow loop
W_BACK = 40.0         # deg/s, tipping back to stop
TILT_MAX = 128.0
TH_GEO_LO, TH_GEO_HI = 86.3, 91.7   # where plain geometry says ~150 mL reaches the lip (88.5..89.9)
CARRY_TILT = 35.0
LAG_DEFAULT = 0.08    # s, how far the tool trails its command if it could not be measured
LEAD_FRAC = 0.8       # share of the measured lag that quick moves are advanced by


# ----------------------------------------------------------------------------- small maths
def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _smooth_rate(x):
    return 6.0 * x * (1.0 - x) if 0.0 < x < 1.0 else 0.0


def _glide(a, b, tt, T, lead=0.0, over=False):
    """Point gliding from a to b in T seconds; `lead` advances it to make up for the tool's lag."""
    x = min(1.0, max(0.0, tt / T))
    s = _smooth(x) + lead * _smooth_rate(x) / T
    if not over:
        s = min(1.0, s)
    return a + (b - a) * s


def _q2m(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _m2q(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / (np.linalg.norm(q) or 1.0)


def _roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _vec(v, n=3):
    return np.array([float(x) for x in list(v)[:n]], dtype=float)


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


# ----------------------------------------------------------------------------- geometry of the flask in the hand
def _lip(pos, up):
    """Lowest point of the flask's rim (where the agar leaves)."""
    c = pos + S["H"] * up
    d = up[2] * up - np.array([0.0, 0.0, 1.0])
    n = float(np.linalg.norm(d))
    d = np.array([-1.0, 0.0, 0.0]) if n < 1e-6 else d / n
    return c + S["r_lip"] * d


def _lip_offset_pred(theta_deg):
    """Lip minus grip point (x, z) for a flask tipped by theta towards -X, if it sits true in the hand."""
    th = math.radians(theta_deg)
    a = S["H"] - S["hg"]
    return np.array([-a * math.sin(th) - S["r_lip"] * math.cos(th), a * math.cos(th) - S["r_lip"] * math.sin(th)])


def _grip_height(theta_deg):
    """Height of the grip point that keeps the flask's foot and the hand clear of bench, dish and lamp."""
    th = math.radians(max(0.0, theta_deg))
    if theta_deg <= 45.0:
        c = 0.07
    elif theta_deg >= 70.0:
        c = 0.045
    else:
        c = 0.07 - 0.025 * (theta_deg - 45.0) / 25.0
    return max(Z_POUR, c + S["hg"] * math.cos(th) + S["R_base"] * math.sin(th))


def _back_dx(theta_deg, clearance):
    """How far back (+X) from the pouring place the flask must be for the pour hand, taken as the box
    of the brief, to stay `clearance` away from the lid hand (also a box) standing over the dish."""
    th = math.radians(theta_deg)
    half = HAND_HALF_WIDE * abs(math.cos(th)) + HAND_HALF_THICK * abs(math.sin(th))
    xg_needed = HAND_HALF_THICK + clearance + half            # grip point, from the dish centre
    xg_pour = (S["lip_xy"][0] - S["dish_x"]) - _lip_offset_pred(theta_deg)[0]
    return max(0.0, xg_needed - xg_pour)


def _scan_rate(tilt):
    if tilt < 45.0:
        return 8.0
    if tilt < 80.0:
        return 5.0
    if tilt < TH_GEO_LO:
        return 2.0
    if tilt < TH_GEO_HI:
        return 0.5
    return 1.5


# ----------------------------------------------------------------------------- set-up
def reset(info):
    S.clear()
    S["info"] = info if isinstance(info, dict) else {}


def _init(obs):
    info = S.get("info", {})
    lab = info.get("labware", {}) if isinstance(info, dict) else {}
    fl, di = lab.get("flask", {}), lab.get("dish", {})
    arms = info.get("arms", {}) if isinstance(info, dict) else {}
    S["H"] = float(fl.get("height_m", 0.18))
    S["r_lip"] = float(fl.get("neck_inner_radius_m", 0.0152))
    S["R_base"] = float(fl.get("base_radius_m", 0.0525))
    neck0 = float(fl.get("neck_starts_at_z_m", 0.144))
    S["skirt"] = float(di.get("lid_height_m", 0.0075))
    S["p_contact"] = float(arms.get("pour", {}).get("grip_at_contact_m", 0.0096))
    S["l_contact"] = float(arms.get("lid", {}).get("grip_at_contact_m", 0.0338))
    S["dt"] = float(info.get("control_dt_s", 0.02)) if isinstance(info, dict) else 0.02

    o, a = obs["objects"], obs["arms"]
    S["F0"] = _vec(o["flask"]["pos"])
    S["z_rest"] = float(S["F0"][2])
    S["p_start"] = _vec(a["pour"]["tool_pos"])
    hg = float(S["p_start"][2] - S["F0"][2])
    S["hg"] = min(max(hg, neck0 + 0.011), S["H"] - 0.011)
    S["R0"] = _q2m(a["pour"]["tool_quat"])
    S["p_quat"] = _vec(a["pour"]["tool_quat"], 4)
    S["l_quat"] = [float(v) for v in a["lid"]["tool_quat"]]
    S["l_start"] = _vec(a["lid"]["tool_pos"])
    lid0, base0 = _vec(o["dish_lid"]["pos"]), _vec(o["dish_base"]["pos"])
    S["seat_off"] = lid0[:2] - base0[:2]
    S["seat_dz"] = float(lid0[2] - base0[2])
    S["flame"] = _vec(o["flame"], 2)
    S["V0"] = float(obs["liquid"]["flask_ml"])
    S["dish_x"] = float(base0[0])

    # where the lip goes: over the dish, a little to the flask side, well inside the flame circle
    dy = float(base0[1] - S["flame"][1])
    xmax = float(S["flame"][0]) + math.sqrt(max(1e-8, LIP_MAX_FLAME ** 2 - dy * dy))
    S["lip_xy"] = np.array([min(float(base0[0]) + LIP_DX, xmax), float(base0[1])])
    S["grasp_pos"] = np.array([S["F0"][0], S["F0"][1], S["F0"][2] + S["hg"]])
    S["x_untilt"] = max(float(S["F0"][0]) + 0.012, float(base0[0]) + 0.185)

    S["p_state"], S["p_t0"] = "APPROACH", float(obs["t"])
    S["l_state"], S["l_t0"] = "PARK", float(obs["t"])
    S["p_pos_cmd"] = S["p_start"].copy()
    S["l_pos_cmd"] = S["l_start"].copy()
    S["p_grip"] = 0.035
    S["l_grip"] = 0.04
    S["th_des"] = 0.0
    S["droop"] = 0.0
    S["lip_dx"] = 0.0
    S["lip_lead"] = 0.0
    S["wait_dx"] = 0.08
    S["tilt_hist"] = []
    S["th0"] = None
    S["k_est"] = 5.0
    S["G_ff"] = G_GEO
    S["T_stop"] = 0.10
    S["cal"] = []
    S["retries"] = 0
    S["lag_p"], S["lag_l"] = LAG_DEFAULT, LAG_DEFAULT
    S["lag_p_s"], S["lag_l_s"] = [], []
    S["park"] = np.array([S["l_start"][0], S["l_start"][1] + PARK_DY, S["l_start"][2]])
    S["init"] = True


def _sense(obs, t):
    o, a, liq = obs["objects"], obs["arms"], obs["liquid"]
    m = {"t": t}
    m["pt"] = _vec(a["pour"]["tool_pos"])
    m["pR"] = _q2m(a["pour"]["tool_quat"])
    m["p_open"] = float(a["pour"]["opening"])
    m["lt"] = _vec(a["lid"]["tool_pos"])
    m["l_open"] = float(a["lid"]["opening"])
    m["fpos"] = _vec(o["flask"]["pos"])
    up = _vec(o["flask"]["up"])
    up = up / (float(np.linalg.norm(up)) or 1.0)
    m["fup"] = up
    m["tilt"] = math.degrees(math.atan2(math.hypot(up[0], up[1]), up[2]))
    m["tilt_x"] = math.degrees(math.atan2(-up[0], up[2]))
    m["lip"] = _lip(m["fpos"], up)
    m["base"] = _vec(o["dish_base"]["pos"])
    m["lid"] = _vec(o["dish_lid"]["pos"])
    m["seated"] = bool(obs.get("lid_seated", True))
    m["flow"] = float(liq["flow_ml_s"])
    m["flask_ml"] = float(liq["flask_ml"])
    m["dish_ml"] = float(liq["dish_ml"])
    m["spilled"] = float(liq["spilled_ml"])
    ah = -m["pR"][:, 0]
    m["roll"] = math.degrees(math.atan2(-ah[0], ah[2]))
    rel = m["lid"][:2] - m["base"][:2] - S["seat_off"]
    m["lid_rel"] = rel
    m["lid_dy"] = float(rel[1])
    m["lid_up"] = float(m["lid"][2] - m["base"][2] - S["seat_dz"])
    prev_rel = S.get("prev_lid_rel", rel)
    m["lid_speed"] = float(np.linalg.norm(rel - prev_rel)) / S["dt"]
    S["prev_lid_rel"] = rel.copy()
    m["poured"] = S["V0"] - m["flask_ml"]
    m["eff"] = m["poured"] - m["spilled"]          # what is, or will be, in the dish
    prev = S.get("prev_flask_ml", m["flask_ml"])
    m["leaving"] = (m["flow"] > 1e-9) or (prev - m["flask_ml"] > 1e-7)
    S["tilt_hist"].append(m["tilt"])
    if len(S["tilt_hist"]) > 12:
        S["tilt_hist"].pop(0)
    return m


def _say(*a):
    try:
        print("[policy]", *a)
    except Exception:
        pass


def _lag_sample(key, prev_cmd, new_cmd, meas):
    """While a hand glides: how many seconds does the tool trail its command?"""
    v = (new_cmd - prev_cmd) / S["dt"]
    sp = float(np.linalg.norm(v))
    if sp > 0.10:
        S[key + "_s"].append(float(np.dot(prev_cmd - meas, v)) / (sp * sp) + S["dt"])
        if len(S[key + "_s"]) >= 6:
            S[key] = min(0.14, max(0.0, _median(S[key + "_s"])))


# ----------------------------------------------------------------------------- pour arm
def _p_go(state, t):
    S["p_state"], S["p_t0"] = state, t
    S["p_enter"] = True


def _pour_cmd(pos, max_step=0.012):
    pos = np.array(pos, dtype=float)
    d = pos - S["p_pos_cmd"]
    n = float(np.linalg.norm(d))
    if n > max_step:
        pos = S["p_pos_cmd"] + d * (max_step / n)
    if S["p_state"] == "TO_WAIT":
        _lag_sample("lag_p", S["p_pos_cmd"], pos, S["m"]["pt"])
    S["p_pos_cmd"] = pos
    roll = S["th_des"] - S["droop"]
    q = _m2q(_roty(-math.radians(roll)) @ S["R0"])
    if float(np.dot(q, S["p_quat"])) < 0.0:
        q = -q
    S["p_quat"] = q
    return {"pos": [float(v) for v in pos], "quat": [float(v) for v in q], "grip": float(S["p_grip"])}


def _lip_servo(m):
    """Tool target that puts the observed lip over its target, at the height that suits the tilt."""
    off = m["lip"][:2] - m["pt"][:2]
    xy = S["lip_xy"] + np.array([S["lip_dx"] + S["lip_lead"], 0.0]) - off
    return np.array([xy[0], xy[1], _grip_height(S["th_des"])])


def _pour(m, t):
    st = S["p_state"]
    tt = t - S["p_t0"]
    dt = S["dt"]
    enter = S.pop("p_enter", False)
    closed = S["p_contact"] - 0.005
    S["lip_lead"] = 0.0

    # the flask may sit a little off true in the fingers: learn by how much, and allow for it
    if st in ("SCAN", "BACKOFF", "TO_WAIT", "WAIT", "MOVEIN", "POUR", "FINISH", "RETREAT", "UNTILT") or \
            (st == "CARRY" and tt > 0.5):
        b = m["tilt_x"] - m["roll"]
        S["droop"] += 0.08 * (max(-8.0, min(8.0, b)) - S["droop"])

    if st == "APPROACH":
        pos = _glide(S["p_start"], S["grasp_pos"], tt, 1.8)
        S["p_grip"] = 0.035
        if tt >= 1.9 and (float(np.linalg.norm(m["pt"] - S["grasp_pos"])) < 0.001 or tt >= 2.6):
            _p_go("CLOSE", t)
        return _pour_cmd(pos)

    if st == "CLOSE":
        S["p_grip"] = 0.035 + (closed - 0.035) * min(1.0, tt / 0.3)
        if tt >= 0.7:
            _p_go("LIFT", t)
        return _pour_cmd(S["grasp_pos"])

    if st == "LIFT":
        S["p_grip"] = closed
        top = S["grasp_pos"].copy()
        top[2] = _grip_height(0.0)
        if tt >= 1.1:
            _p_go("CARRY", t)
        return _pour_cmd(_glide(S["grasp_pos"], top, tt, 1.0))

    if st == "CARRY":
        s = _smooth(tt / 3.0)
        S["th_des"] = CARRY_TILT * s
        off = _lip_offset_pred(CARRY_TILT)
        goal_xy = S["lip_xy"] - np.array([off[0], 0.0])
        xy = S["grasp_pos"][:2] + (goal_xy - S["grasp_pos"][:2]) * s
        if tt >= 3.1:
            S["no_flow_tilt"] = m["tilt"]
            _p_go("SCAN", t)
        return _pour_cmd([xy[0], xy[1], _grip_height(S["th_des"])])

    if st == "SCAN":
        # tip slowly over the closed dish until the first agar leaves: that is this flask's pouring tilt
        if m["leaving"]:
            S["th0"] = float(S.get("no_flow_tilt", m["tilt"]))
            h = S["tilt_hist"]
            S["w_cal"] = max(0.2, (h[-1] - h[-6]) / (5 * dt)) if len(h) >= 6 else _scan_rate(m["tilt"])
            S["t_detect"] = t
            S["t_last_flow"] = t
            S["cal"] = [(m["tilt"] - S["th0"], m["flow"])]
            S["th_des"] = min(S["th_des"], m["tilt"])
            _p_go("BACKOFF", t)
        else:
            S["no_flow_tilt"] = m["tilt"]
            S["th_des"] = min(S["th_des"] + _scan_rate(m["tilt"]) * dt, m["tilt"] + 1.5, TILT_MAX)
            if S["th_des"] >= TILT_MAX - 1e-6 and m["tilt"] > TILT_MAX - 1.0:
                S["th0"] = m["tilt"]          # nothing came out at all: go on with what we have
                _say("no flow up to", round(m["tilt"], 1), "deg")
                _p_go("TO_WAIT", t)
        return _pour_cmd(_lip_servo(m), 0.004)

    if st == "BACKOFF":
        if m["leaving"]:
            S["t_last_flow"] = t
            S["cal"].append((m["tilt"] - S["th0"], m["flow"]))
        S["th_des"] = max(S["th0"] - 2.5, S["th_des"] - 30.0 * dt)
        if (tt > 0.3 and t - S["t_last_flow"] > 0.15 and m["tilt"] < S["th0"] - 1.5) or tt > 2.0:
            ratios = [f / max(e, 0.004) for (e, f) in S["cal"] if f > 0.0]
            fpk = max([f for (_, f) in S["cal"]] + [0.0])
            if ratios:
                S["k_est"] = min(400.0, max(1.0, max(ratios)))
            if S["k_est"] >= 150.0 and fpk > 0.0:
                S["G_ff"] = min(40.0, max(8.0, fpk / S["w_cal"]))
            S["T_stop"] = min(0.2, max(0.08, S["t_last_flow"] - S["t_detect"] + dt))
            _say("pours from %.2f deg; gain ~%.1f mL/s/deg; peak %.2f mL/s at %.2f deg/s; stop %.2fs; lost %.2f mL; t=%.1f"
                 % (S["th0"], S["k_est"], fpk, S["w_cal"], S["T_stop"], m["poured"], t))
            _p_go("TO_WAIT", t)
        return _pour_cmd(_lip_servo(m), 0.004)

    if st == "TO_WAIT":
        if enter:
            S["wait_dx"] = max(0.06, _back_dx(S["th0"] - 2.5, WAIT_CLEAR))
        S["th_des"] = max(S["th0"] - 2.5, S["th_des"] - 30.0 * dt)
        S["lip_dx"] = S["wait_dx"] * _smooth(tt / 0.6)
        if tt >= 0.75:
            _p_go("WAIT", t)
        return _pour_cmd(_lip_servo(m))

    if st == "WAIT":
        S["lip_dx"] = S["wait_dx"]
        S["th_des"] = S["th0"] - 2.5
        if S["l_state"] in ("AWAY", "HOLD") and m["lid_up"] >= 0.008:
            S["mi_t"] = 0.0
            _p_go("MOVEIN", t)
        return _pour_cmd(_lip_servo(m))

    if st == "MOVEIN":
        # glide in; do not pass the gate until the lid hand is seen to be out of the way
        T = 0.30
        clear = m["lid_dy"] >= 0.125 and m["lid_up"] >= 0.008
        gate = _back_dx(S["th_des"], PASS_CLEAR if (m["lid_dy"] >= 0.06 and m["lid_up"] >= 0.008) else WRIST_CLEAR)
        tn = S["mi_t"] + dt
        dx_next = S["wait_dx"] * (1.0 - _smooth(tn / T))
        if clear or dx_next >= gate:
            S["mi_t"] = tn
            vel = -S["wait_dx"] * _smooth_rate(min(1.0, tn / T)) / T
        else:
            vel = 0.0
        dx = S["wait_dx"] * (1.0 - _smooth(S["mi_t"] / T))
        lead = LEAD_FRAC * S["lag_p"] * vel
        lead = max(lead, -dx)                                   # never command past the pouring place
        if not clear:
            lead = max(lead, gate - dx)                         # nor past the gate
        S["lip_dx"], S["lip_lead"] = dx, lead
        S["th_des"] = min(S["th0"] - 0.6, S["th_des"] + 8.0 * dt)
        err = m["lip"][:2] - S["lip_xy"]
        flame_d = float(np.linalg.norm(m["lip"][:2] - S["flame"]))
        if clear and m["lid_dy"] >= 0.13 and S["mi_t"] >= T and abs(err[0]) < 0.008 and abs(err[1]) < 0.005 \
                and flame_d < 0.097:
            S["target_eff"] = TARGET_ML
            S["pour_live"] = False
            _p_go("POUR", t)
        return _pour_cmd(_lip_servo(m))

    if st == "POUR":
        S["lip_dx"] = 0.0
        th0, tilt, f = S["th0"], m["tilt"], m["flow"]
        e = tilt - th0
        if f > 0.2 and e > 0.05:
            S["k_est"] = min(400.0, max(S["k_est"], f / e))
        k = S["k_est"]
        rem = S["target_eff"] - m["eff"]
        f_des = min(F_STAR, max(F_MIN, rem / T_TAPER))
        t_open = t - S.get("t_open0", t)
        if t_open > 2.5:                       # running late: hurry
            f_des = max(f_des, min(35.0, rem / max(0.25, 3.1 - t_open)))
        runon = f * (0.6 * S["T_stop"] + 0.5 * min(20.0, f / k) / W_BACK)
        late_enough = t_open > 3.6 and (m["eff"] + runon) >= 20.9   # out of time and the floor will be covered
        if rem - runon <= 0.0 or late_enough:
            S["x_pour_tool"] = float(m["pt"][0])
            _say("stop tipping: left flask %.2f, spilled %.2f, flow %.1f, t_open %.2f" % (m["poured"], m["spilled"], f, t_open))
            _p_go("FINISH", t)
        else:
            if (not S["pour_live"]) and (not m["leaving"]):
                if S["th_des"] < th0 - 0.2 - 1e-9:
                    S["th_des"] = min(th0 - 0.2, S["th_des"] + 10.0 * dt)
                else:                          # creep over the edge until the agar comes
                    S["th_des"] += min(3.0, max(1.0, f_des / S["G_ff"] + f_des / (k * T_C))) * dt
            else:
                S["pour_live"] = True
                w = f_des / S["G_ff"] + (f_des - f) / (k * T_C)
                w = min(W_FWD, max(-W_REV, w))
                S["th_des"] += w * dt
            S["th_des"] = min(S["th_des"], tilt + 2.0, TILT_MAX)
        return _pour_cmd(_lip_servo(m))

    if st == "FINISH":
        if enter:
            S["dry_steps"] = 0
        S["th_des"] = max(S["th0"] - 2.5, S["th_des"] - W_BACK * dt)
        S["dry_steps"] = 0 if m["leaving"] else S["dry_steps"] + 1
        if (S["dry_steps"] >= 2 and tt >= 0.06) or tt > 1.2:
            S["ret_from"] = S["p_pos_cmd"].copy()
            S["ret_gate"] = S.get("x_pour_tool", float(m["pt"][0])) + max(0.03, _back_dx(S["th0"] - 2.5, PASS_CLEAR) - 0.02)
            _p_go("RETREAT", t)
        return _pour_cmd(_lip_servo(m))

    if st == "RETREAT":
        S["th_des"] = max(S["th0"] - 2.5, S["th_des"] - W_BACK * dt)
        goal = np.array([S["x_untilt"], S["F0"][1], S["ret_from"][2]])
        d = goal - S["ret_from"]
        dist = float(np.linalg.norm(d)) or 1e-9
        adv = min(dist, 0.5 * (tt + dt + LEAD_FRAC * S["lag_p"]))        # 0.5 m/s, straight back
        if tt >= dist / 0.5 + 0.35:
            S["untilt_from"] = S["th_des"]
            _p_go("UNTILT", t)
        return _pour_cmd(S["ret_from"] + d * (adv / dist), 0.03)

    if st == "UNTILT":
        T = S["untilt_from"] / 30.0 + 0.5
        S["th_des"] = S["untilt_from"] * (1.0 - _smooth(tt / T))
        pos = [S["x_untilt"], S["F0"][1], _grip_height(S["th_des"])]
        if tt >= T + 0.3 and (S["l_state"] == "DONE" or tt >= T + 6.0):
            _p_go("LOWER", t)
        return _pour_cmd(pos)

    if st == "LOWER":
        if enter:
            S["low_from"] = S["p_pos_cmd"].copy()
            S["low_z0"] = float(S["p_pos_cmd"][2])
            S["low_goal"] = S["low_z0"] - (float(m["fpos"][2]) - S["z_rest"] - 0.004)
            S["creep"] = 0.0
            S["low_hist"] = []
        S["th_des"] = 0.0
        s_xy = _smooth(tt / 1.0)                 # back over the flask's own place, then down
        hx = S["low_from"][0] + (S["F0"][0] - S["low_from"][0]) * s_xy
        hy = S["low_from"][1] + (S["F0"][1] - S["low_from"][1]) * s_xy
        z = S["low_z0"] + (S["low_goal"] - S["low_z0"]) * _smooth((tt - 0.6) / 1.3)
        if tt > 2.1:
            S["creep"] += 0.0001               # 5 mm/s
            z = S["low_goal"] - S["creep"]
            S["low_hist"].append(float(m["fpos"][2]))
            h = S["low_hist"]
            stuck = len(h) > 8 and (h[-8] - h[-1]) < 0.00015
            down = float(m["fpos"][2]) <= S["z_rest"] + 0.0008
            if down or stuck or S["creep"] >= 0.006 or float(S["p_pos_cmd"][2] - m["pt"][2]) < -0.0015:
                S["rel_pos"] = m["pt"].copy()
                _p_go("RELEASE", t)
        return _pour_cmd([hx, hy, z])

    if st == "RELEASE":
        S["p_grip"] = closed + (0.035 - closed) * min(1.0, tt / 0.25)
        if tt >= 0.7:
            S["back_from"] = S["p_pos_cmd"].copy()
            _p_go("BACK", t)
        return _pour_cmd(S["rel_pos"], 0.0005)

    if st == "BACK":
        S["p_grip"] = 0.035
        pos = S["back_from"] + np.array([0.0, -0.10, 0.0]) * _smooth(tt / 1.2)
        if tt >= 1.4:
            _p_go("DONE", t)
        return _pour_cmd(pos)

    S["p_grip"] = 0.035
    return _pour_cmd(S["p_pos_cmd"])


# ----------------------------------------------------------------------------- lid arm
def _l_go(state, t):
    S["l_state"], S["l_t0"] = state, t
    S["l_enter"] = True


def _lid_cmd(pos, max_step=0.016):
    pos = np.array(pos, dtype=float)
    d = pos - S["l_pos_cmd"]
    n = float(np.linalg.norm(d))
    if n > max_step:
        pos = S["l_pos_cmd"] + d * (max_step / n)
    if S["l_state"] == "PARK":
        _lag_sample("lag_l", S["l_pos_cmd"], pos, S["m"]["lt"])
    S["l_pos_cmd"] = pos
    return {"pos": [float(v) for v in pos], "quat": list(S["l_quat"]), "grip": float(S["l_grip"])}


def _lid(m, t):
    st = S["l_state"]
    tt = t - S["l_t0"]
    enter = S.pop("l_enter", False)
    closed = S["l_contact"] - 0.004
    lead = LEAD_FRAC * S["lag_l"]

    if (not m["seated"]) and "t_open0" not in S and st in ("LIFT", "AWAY", "HOLD"):
        S["t_open0"] = t

    if st == "PARK":
        S["l_grip"] = 0.04
        if S["p_state"] == "WAIT" and t - S["p_t0"] >= 0.1:
            _l_go("COME", t)
        return _lid_cmd(_glide(S["l_start"], S["park"], tt, 1.2))

    if st == "COME":
        if enter:
            S["come_from"] = S["l_pos_cmd"].copy()
            S["above"] = np.array([m["lid"][0], m["lid"][1], S["l_start"][2]])
        if tt >= 1.0:
            _l_go("DOWN", t)
        return _lid_cmd(_glide(S["come_from"], S["above"], tt, 1.0))

    if st == "DOWN":
        if enter:
            S["down_from"] = S["l_pos_cmd"].copy()
            S["grasp_l"] = np.array([m["lid"][0], m["lid"][1], m["lid"][2] + GRASP_FRAC * S["skirt"]])
        S["l_grip"] = 0.04
        there = float(np.linalg.norm(m["lt"] - S["grasp_l"])) < 0.0004
        if tt >= 1.3 and (there or tt >= 2.2):
            _l_go("GRIP", t)
        return _lid_cmd(_glide(S["down_from"], S["grasp_l"], tt, 1.2))

    if st == "GRIP":
        S["l_grip"] = closed
        if tt >= 0.55 and S["p_state"] == "WAIT":
            S["lift_from"] = S["l_pos_cmd"].copy()
            _l_go("LIFT", t)
        return _lid_cmd(S["grasp_l"])

    if st == "LIFT":
        S["l_grip"] = closed
        pos = S["lift_from"].copy()
        pos[2] += LID_LIFT * _smooth(tt / 0.10)
        if m["lid_up"] >= 0.0085:
            S["away_from"] = np.array([S["lift_from"][0], S["lift_from"][1], S["lift_from"][2] + LID_LIFT])
            _l_go("AWAY", t)
        elif tt > 0.7 and m["lid_up"] < 0.004 and S["retries"] < 2:
            S["retries"] += 1                  # the lid did not come up with the hand: take it again
            _say("lid not lifted, trying again")
            _l_go("DOWN", t)
        return _lid_cmd(pos)

    if st == "AWAY":
        far = S["away_from"] + np.array([0.0, AWAY_DY, 0.0])
        if tt >= 0.45:
            _l_go("HOLD", t)
        return _lid_cmd(_glide(S["away_from"], far, tt, 0.45, lead, over=True))

    if st == "HOLD":
        pos = S["away_from"] + np.array([0.0, AWAY_DY, 0.0])
        gone = S["p_state"] in ("UNTILT", "LOWER", "RELEASE", "BACK", "DONE") or \
            (S["p_state"] == "RETREAT" and m["pt"][0] >= S.get("ret_gate", 1e9))
        if gone:
            S["lb_from"] = S["l_pos_cmd"].copy()
            S["tool_minus_lid"] = m["lt"][:2] - m["lid"][:2]
            _l_go("LBACK", t)
        return _lid_cmd(pos)

    seat_xy = m["base"][:2] + S["seat_off"]

    if st == "LBACK":
        goal = np.array([seat_xy[0] + S["tool_minus_lid"][0], seat_xy[1] + S["tool_minus_lid"][1], S["lb_from"][2]])
        err = float(np.linalg.norm(m["lid_rel"]))
        if tt >= 0.30 and ((err < 0.0015 and m["lid_speed"] < 0.03) or tt > 1.5):
            S["seat_z0"] = float(S["l_pos_cmd"][2])
            _l_go("SEAT", t)
        return _lid_cmd(_glide(S["lb_from"], goal, tt, 0.45, lead, over=True))

    if st == "SEAT":
        if enter:
            S["seat_hold"] = None
        xy = m["lt"][:2] + (seat_xy - m["lid"][:2])          # steer the lid itself onto its seat
        z_slow = S["grasp_l"][2] + 0.0025                    # quick down to here, then gently onto the seat
        if tt < 0.18:
            z = _glide(S["seat_z0"], z_slow, tt, 0.18, lead)
        else:
            z = max(S["grasp_l"][2], z_slow - 0.02 * (tt - 0.18))
        if float(np.linalg.norm(m["lid_rel"])) > 0.0010:      # not over the base yet: stay above its rim
            z = max(z, S["grasp_l"][2] + 0.0095)
        if S["seat_hold"] is None and tt >= 0.08 and (m["seated"] and m["lid_up"] <= 0.0004):
            S["seat_hold"] = float(m["lt"][2])
        if S["seat_hold"] is not None:
            z = max(z, S["seat_hold"] - 0.0003)
        if (S["seat_hold"] is not None and tt >= 0.15) or tt >= 0.8:
            S["rel_l"] = np.array([m["lt"][0], m["lt"][1], max(float(m["lt"][2]), S["grasp_l"][2])])
            _say("lid back on at t=%.2f, open for about %.2f s; dish %.2f mL, spilled %.2f mL"
                 % (t, t - S.get("t_open0", t), m["dish_ml"], m["spilled"]))
            _l_go("LRELEASE", t)
        return _lid_cmd([xy[0], xy[1], z], 0.004)

    if st == "LRELEASE":
        S["l_grip"] = 0.04
        if tt >= 0.4:
            S["up_from"] = S["l_pos_cmd"].copy()
            _l_go("UP", t)
        return _lid_cmd(S["rel_l"], 0.0005)

    if st == "UP":
        S["l_grip"] = 0.04
        goal = np.array([S["up_from"][0], S["up_from"][1], S["l_start"][2]])
        if tt >= 1.1:
            S["repark_from"] = S["l_pos_cmd"].copy()
            _l_go("REPARK", t)
        return _lid_cmd(_glide(S["up_from"], goal, tt, 1.0))

    if st == "REPARK":                           # stand aside again, out of the pour hand's way
        S["l_grip"] = 0.04
        if tt >= 1.1:
            _l_go("DONE", t)
        return _lid_cmd(_glide(S["repark_from"], S["park"], tt, 1.0))

    S["l_grip"] = 0.04
    return _lid_cmd(S["l_pos_cmd"])


# ----------------------------------------------------------------------------- entry point
def _act(obs):
    t = float(obs["t"])
    if "init" not in S:
        _init(obs)
    m = _sense(obs, t)
    S["m"] = m
    cp = _pour(m, t)
    cl = _lid(m, t)
    S["prev_flask_ml"] = m["flask_ml"]
    S["last"] = {"pour": cp, "lid": cl}
    if S["p_state"] == "DONE" and S["l_state"] == "DONE":
        return None
    return S["last"]


def act(obs):
    try:
        return _act(obs)
    except Exception as exc:                    # never let a slip of mine drop the arms mid-episode
        if not S.get("complained"):
            S["complained"] = True
            _say("error:", repr(exc))
        last = S.get("last")
        if last is not None:
            return last
        a = obs["arms"]
        return {"pour": {"pos": [float(v) for v in a["pour"]["tool_pos"]],
                         "quat": [float(v) for v in a["pour"]["tool_quat"]], "grip": 0.035},
                "lid": {"pos": [float(v) for v in a["lid"]["tool_pos"]],
                        "quat": [float(v) for v in a["lid"]["tool_quat"]], "grip": 0.04}}
