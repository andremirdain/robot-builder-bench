"""Pour one agar plate: pour arm tips the flask over the dish, lid arm holds the lid aside.

Both arms are driven in joint space by a small damped-least-squares IK (Panda kinematics,
verified against the first observation). The pour itself is closed-loop on the observed flow.
"""

import math
import numpy as np

# ----------------------------------------------------------------------------- kinematics
_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]
_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
_AL = [0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2]
_C45 = math.sqrt(0.5)
_RZ_M45 = np.array([[_C45, _C45, 0.0], [-_C45, _C45, 0.0], [0.0, 0.0, 1.0]])
TOOL_OFF = {"pour": 0.1334, "lid": 0.1304}


def _tf(a, d, al, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0.0, a],
                     [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca],
                     [0.0, 0.0, 0.0, 1.0]])


def fk_all(q, arm):
    """Joint frames (list of 4x4) and tool pose (4x4)."""
    T = ARM[arm]["base"].copy()
    frames = []
    for i in range(7):
        T = T @ _tf(_A[i], _D[i], _AL[i], q[i])
        frames.append(T)
    Tf = T @ _tf(0.0, 0.107, 0.0, 0.0)
    Tt = np.eye(4)
    Tt[:3, :3] = Tf[:3, :3] @ _RZ_M45
    Tt[:3, 3] = Tf[:3, 3] + Tf[:3, :3] @ np.array([0.0, 0.0, TOOL_OFF[arm]])
    return frames, Tt


def quat_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rotvec(R):
    """Axis-angle vector of rotation matrix R."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    ang = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(ang)
    if s < 1e-6:
        if ang < 1e-3:
            return 0.5 * v
        # near pi: extract axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(ax))
        axis = R[:, i] + np.eye(3)[:, i]
        axis = axis / np.linalg.norm(axis)
        return axis * ang
    return v * (ang / (2.0 * s))


def Ry(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def ik(arm, q0, T_des, iters=6):
    """Damped least squares from q0 toward T_des, with a weak pull to the rest posture."""
    q = np.array(q0, dtype=float)
    lo, hi = ARM[arm]["lo"], ARM[arm]["hi"]
    rest = ARM[arm]["rest"]
    for _ in range(iters):
        frames, Tt = fk_all(q, arm)
        p = Tt[:3, 3]
        e = np.concatenate([T_des[:3, 3] - p, 0.5 * rotvec(T_des[:3, :3] @ Tt[:3, :3].T)])
        J = np.zeros((6, 7))
        for i, F in enumerate(frames):
            z = F[:3, 2]
            J[:3, i] = np.cross(z, p - F[:3, 3])
            J[3:, i] = 0.5 * z
        lam2 = 1e-4
        JJt = J @ J.T + lam2 * np.eye(6)
        Jp = J.T @ np.linalg.inv(JJt)
        dq = Jp @ e
        null = (np.eye(7) - Jp @ J) @ (0.3 * (rest - q))
        # also push away from joint limits
        span = hi - lo
        mid = (hi + lo) / 2.0
        null += (np.eye(7) - Jp @ J) @ (-0.2 * ((q - mid) / span) ** 3 * span)
        q = q + dq + null
        q = np.minimum(np.maximum(q, lo + 0.02), hi - 0.02)
    return q


# ----------------------------------------------------------------------------- helpers
def ss(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def lerp(a, b, s):
    return a + (b - a) * s


ARM = {}
S = {}

# flask geometry (from the brief)
H_LIP = 0.18      # rim height above the foot
R_LIP = 0.016     # radius of the pouring lip
H_GRASP = 0.162   # neck height at which the tool point holds it

# plan constants
LIP_Z = 0.115          # lip height while pouring (keeps the pour hand's palm off the bench)
TH_PRE = 80.0          # tilt while waiting beside the dish, lid still on
TH_IN = 84.0           # tilt reached when the lip arrives over the dish
TARGET_ML = 23.3       # agar to have in the dish
Q_REF = 14.0           # flow aimed at, mL/s
OPEN_FORCE_STOP = 3.5  # s of open time after which the pour is stopped whatever happens
LID_PARK_DY = 0.16
LID_RETURN_DELAY = 0.10
LID_PARK_DX = -0.01
LID_PARK_DZ = 0.03


def reset(info):
    S.clear()
    ARM.clear()
    for name in ("pour", "lid"):
        a = info["arms"][name]
        yaw = math.radians(a["base_yaw_deg"])
        base = np.eye(4)
        base[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        base[0, 3], base[1, 3] = a["base_xy"][0], a["base_xy"][1]
        lim = np.array(a["joint_limits_rad"], dtype=float)
        ARM[name] = {"base": base, "lo": lim[:, 0], "hi": lim[:, 1],
                     "vmax": np.array(a["joint_speed_limit_rad_s"], dtype=float),
                     "rest": None}
    S["dt"] = float(info.get("control_dt_s", 0.02))
    S["c_pour"] = float(info["arms"]["pour"]["grip_at_contact_m"])
    S["c_lid"] = float(info["arms"]["lid"]["grip_at_contact_m"])
    lab = info.get("labware", {})
    S["skirt"] = float(lab.get("dish", {}).get("lid_height_m", 0.0075))
    S["seat_z"] = float(lab.get("dish", {}).get("seated_lid_underside_above_bench_m", 0.0076))
    S["flame_r"] = float(info.get("numbers", {}).get("flame_radius_m", 0.1))


# ----------------------------------------------------------------------------- flask poses
def flask_T(theta_deg, L):
    """Flask pose with tilt theta (top toward -X) and its lowest rim point at L."""
    th = math.radians(theta_deg)
    a = np.array([-math.sin(th), 0.0, math.cos(th)])
    d = np.array([-math.cos(th), 0.0, -math.sin(th)])
    F = np.asarray(L, float) - H_LIP * a - R_LIP * d
    return make_T(Ry(-th) @ S["R_f0"], F)


def lip_of(theta_deg, F):
    th = math.radians(theta_deg)
    a = np.array([-math.sin(th), 0.0, math.cos(th)])
    d = np.array([-math.cos(th), 0.0, -math.sin(th)])
    return np.asarray(F, float) + H_LIP * a + R_LIP * d


def lip_actual(obs):
    fl = obs["objects"]["flask"]
    F = np.asarray(fl["pos"], float)
    up = np.asarray(fl["up"], float)
    up = up / np.linalg.norm(up)
    down = np.array([0.0, 0.0, -1.0])
    d = down - np.dot(down, up) * up
    n = np.linalg.norm(d)
    d = d / n if n > 1e-6 else np.array([-1.0, 0.0, 0.0])
    return F + H_LIP * up + R_LIP * d


def tool_from_flask(Tfl):
    return Tfl @ S["T_ft"]


def grab_T_ft(obs):
    fl = obs["objects"]["flask"]
    Tfl = make_T(quat_to_mat(fl["quat"]), np.asarray(fl["pos"], float))
    a = obs["arms"]["pour"]
    Tt = make_T(quat_to_mat(a["tool_quat"]), np.asarray(a["tool_pos"], float))
    S["T_ft"] = np.linalg.inv(Tfl) @ Tt
    S["R_f0"] = Tfl[:3, :3].copy()


# ----------------------------------------------------------------------------- commanding
def command(arm, T_des, grip):
    q_prev = S["qcmd"][arm]
    q = ik(arm, q_prev, T_des)
    step = 0.85 * ARM[arm]["vmax"] * S["dt"]
    q = q_prev + np.clip(q - q_prev, -step, step)
    S["qcmd"][arm] = q
    return {"q": [float(v) for v in q], "grip": float(grip)}


def lid_tool_T(p):
    return make_T(S["R_lid"], p)


# ----------------------------------------------------------------------------- main
def first_call(obs):
    S["qcmd"] = {}
    for name in ("pour", "lid"):
        q = np.asarray(obs["arms"][name]["q"], float)
        S["qcmd"][name] = q.copy()
        ARM[name]["rest"] = q.copy()
    pa = obs["arms"]["pour"]
    S["pour_p0"] = np.asarray(pa["tool_pos"], float)
    S["R_pour0"] = quat_to_mat(pa["tool_quat"])
    la = obs["arms"]["lid"]
    S["lid_p0"] = np.asarray(la["tool_pos"], float)
    S["R_lid"] = quat_to_mat(la["tool_quat"])
    o = obs["objects"]
    S["F0"] = np.asarray(o["flask"]["pos"], float)
    S["dish"] = np.asarray(o["dish_base"]["pos"], float)
    S["lid0"] = np.asarray(o["dish_lid"]["pos"], float)
    S["flame"] = np.asarray(o["flame"], float)
    S["V0"] = float(obs["liquid"]["flask_ml"])
    dish, flame = S["dish"], S["flame"]
    # lip position while pouring: a little past the dish centre on the flask side, inside the flame circle
    dy = dish[1] - flame[1]
    rmax = 0.093
    lx = min(dish[0] + 0.014, flame[0] + math.sqrt(max(rmax * rmax - dy * dy, 0.0)))
    S["L_pour"] = np.array([lx, dish[1], LIP_Z])
    S["L_pre"] = np.array([max(lx + 0.07, dish[0] + 0.085), dish[1], LIP_Z])
    S["L_side"] = np.array([max(lx + 0.115, dish[0] + 0.13), dish[1], 0.13])
    # lid grasp and park poses (tool point)
    lid = S["lid0"]
    S["lid_grasp"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    S["lid_park"] = S["lid_grasp"] + np.array([LID_PARK_DX, LID_PARK_DY, LID_PARK_DZ])
    # seat target: lid underside 0.5 mm above its resting height, centred on the base
    S["lid_seat"] = np.array([dish[0] + (lid[0] - dish[0]), dish[1] + (lid[1] - dish[1]),
                              lid[2] + 0.0005 + 0.6 * S["skirt"]])
    S["phase"] = "approach"
    S["t_open"] = None
    S["corr"] = np.zeros(3)
    S["done_at"] = None


T_APPROACH = 0.9
T_CLOSE = 1.4
T_LIFT = 1.8
T_SIDE = 3.0  # tilted to TH_SIDE well clear of the lid hand
T_PRE = 3.4   # flask waiting beside the dish, lid gripped: open
TH_SIDE = 70.0


def act(obs):
    t = float(obs["t"])
    if "qcmd" not in S:
        first_call(obs)
    dt = S["dt"]
    liq = obs["liquid"]
    Q = float(liq.get("flow_ml_s", 0.0))
    poured = S["V0"] - float(liq["flask_ml"])
    spilled = float(liq.get("spilled_ml", 0.0))
    gp_closed = S["c_pour"] - 0.004
    gl_closed = S["c_lid"] - 0.004
    F0 = S["F0"]
    G0 = np.array([F0[0], F0[1], F0[2] + H_GRASP])

    # ------------------------------------------------------------------ lid arm (time-based until open)
    lid_cmd = None
    pour_cmd = None

    if S["t_open"] is None:
        # lid: descend and grip
        if t < 1.0:
            p = lerp(S["lid_p0"], S["lid_grasp"], ss(t / 1.0))
            lid_cmd = command("lid", lid_tool_T(p), 0.04)
        else:
            gl = 0.04 if t < 1.05 else gl_closed
            lid_cmd = command("lid", lid_tool_T(S["lid_grasp"]), gl)
        # pour: approach, close, lift, tilt to waiting pose
        if t < T_APPROACH:
            p = lerp(S["pour_p0"], G0, ss(t / T_APPROACH))
            pour_cmd = command("pour", make_T(S["R_pour0"], p), 0.035)
        elif t < T_CLOSE:
            g = 0.035 if t < T_APPROACH + 0.05 else gp_closed
            if t >= T_CLOSE - 0.06 and "T_ft" not in S:
                grab_T_ft(obs)
            pour_cmd = command("pour", make_T(S["R_pour0"], G0), g)
        else:
            if "T_ft" not in S:
                grab_T_ft(obs)
            if t < T_LIFT:
                s = ss((t - T_CLOSE) / (T_LIFT - T_CLOSE))
                F = F0 + np.array([0.0, 0.0, 0.03 * s])
                Tfl = make_T(S["R_f0"], F)
            elif t < T_SIDE:
                s = ss((t - T_LIFT) / (T_SIDE - T_LIFT))
                L_lift = lip_of(0.0, F0 + np.array([0.0, 0.0, 0.03]))
                Tfl = flask_T(TH_SIDE * s, lerp(L_lift, S["L_side"], s))
            else:
                s = ss((t - T_SIDE) / (T_PRE - T_SIDE))
                Tfl = flask_T(lerp(TH_SIDE, TH_PRE, s), lerp(S["L_side"], S["L_pre"], s))
            pour_cmd = command("pour", tool_from_flask(Tfl), gp_closed)
            if t >= T_PRE and t >= 1.6:
                S["t_open"] = t
                S["phase"] = "move_in"
                S["theta"] = TH_PRE
        return {"pour": pour_cmd, "lid": lid_cmd}

    # ------------------------------------------------------------------ dish open
    tau = t - S["t_open"]
    ph = S["phase"]

    # lid arm
    lt = S.get("t_lid_return")
    if lt is None:
        sz = ss(tau / 0.2)
        sy = ss((tau - 0.06) / 0.50)
        g, pk = S["lid_grasp"], S["lid_park"]
        p = np.array([lerp(g[0], pk[0], sy), lerp(g[1], pk[1], sy), lerp(g[2], pk[2], sz)])
        lid_cmd = command("lid", lid_tool_T(p), gl_closed)
        if tau > 0.25:
            # where the lid sits in the hand, to put it back exactly on its seat
            off = np.asarray(obs["objects"]["dish_lid"]["pos"], float) - np.asarray(obs["arms"]["lid"]["tool_pos"], float)
            nominal = S["lid0"] - S["lid_grasp"]
            if np.linalg.norm(off - nominal) < 0.006:
                S["lid_off"] = off if "lid_off" not in S else 0.8 * S["lid_off"] + 0.2 * off
    else:
        u = t - lt
        if "lid_seat_tool" not in S:
            off = S.get("lid_off", S["lid0"] - S["lid_grasp"])
            S["lid_seat_tool"] = S["lid0"] + np.array([0.0, 0.0, 0.0005]) - off
        pk, st = S["lid_park"], S["lid_seat_tool"]
        sy = ss(u / 0.50)
        z_hover = st[2] + 0.012
        if u < 0.48:
            z = lerp(pk[2], z_hover, ss((u - 0.25) / 0.20))
        else:
            z = lerp(z_hover, st[2], ss((u - 0.48) / 0.14))
        p = np.array([lerp(pk[0], st[0], sy), lerp(pk[1], st[1], sy), z])
        if u < 0.62 + 0.15:
            g = gl_closed
        else:
            g = 0.04
            if S.get("t_lid_release") is None:
                S["t_lid_release"] = t
        tr = S.get("t_lid_release")
        if tr is not None and t - tr > 0.3:
            p = S["lid_seat_tool"] + np.array([0.0, 0.0, 0.10 * ss((t - tr - 0.3) / 0.7)])
        lid_cmd = command("lid", lid_tool_T(p), g)

    # pour arm
    gp = gp_closed
    if ph == "move_in":
        s = ss((tau - 0.28) / 0.30)
        if Q > 0.05 or poured > 0.1:
            # agar already coming before the lip is in place: tip back until it stops
            S["mi_back"] = S.get("mi_back", 0.0) + 20.0 * dt
            S["flowed_early"] = True
        S["theta"] = lerp(TH_PRE, TH_IN, s) - S.get("mi_back", 0.0)
        L = lerp(S["L_pre"], S["L_pour"], s)
        if tau >= 0.58:
            S["phase"] = "flow" if S.get("flowed_early") else "search"
    elif ph == "search":
        th = S["theta"]
        rate = 12.0 if th < 87.0 else (6.0 if th < 91.0 else 12.0)
        S["theta"] = min(th + rate * dt, 112.0)
        L = S["L_pour"]
        if Q > 0.3 or poured > 0.3:
            S["phase"] = "flow"
    elif ph == "flow":
        rate = 8.0 * (1.0 - Q / Q_REF)
        rate = max(-15.0, min(5.0, rate))
        S["theta"] = min(S["theta"] + rate * dt, 112.0)
        L = S["L_pour"]
    else:
        L = None

    if ph in ("search", "flow", "move_in"):
        in_dish = poured - spilled
        if in_dish + 0.15 * max(Q, 0.0) >= TARGET_ML or tau >= OPEN_FORCE_STOP:
            S["phase"] = "stop"
            S["t_stop"] = t
            S["theta_stop"] = S["theta"]
            S["L_stop"] = L.copy()
            ph = "stop"

    if ph in ("search", "flow"):
        # slow correction of the lip position from the observed flask pose
        la = lip_actual(obs)
        err = L - la
        err[2] = 0.0
        S["corr"] = np.clip(S["corr"] + 1.5 * err * dt, -0.012, 0.012)

    if ph == "stop":
        u = t - S["t_stop"]
        S["theta"] = max(S["theta_stop"] - 80.0 * u, TH_PRE - 5.0)
        L = S["L_stop"]
        if u > 0.12 and Q <= 1e-6 and S["theta"] <= S["theta_stop"] - 8.0:
            S["phase"] = "retreat"
            S["t_retreat"] = t
            S["theta_r0"] = S["theta"]
            S["corr_r0"] = S["corr"].copy()
            ph = "retreat"
        elif u > 1.0:
            S["phase"] = "retreat"
            S["t_retreat"] = t
            S["theta_r0"] = S["theta"]
            S["corr_r0"] = S["corr"].copy()
            ph = "retreat"

    if ph == "retreat":
        u = t - S["t_retreat"]
        s = ss(u / 0.25)
        S["theta"] = lerp(S["theta_r0"], TH_PRE - 5.0, s)
        L = lerp(S["L_stop"], S["L_pre"], s)
        S["corr"] = S["corr_r0"] * (1.0 - s)
        if u >= LID_RETURN_DELAY and S.get("t_lid_return") is None:
            S["t_lid_return"] = t
        if u >= 0.3:
            S["phase"] = "back"
            S["t_back"] = t
            ph = "back"

    if ph in ("move_in", "search", "flow", "stop", "retreat"):
        Tfl = flask_T(S["theta"], L + S["corr"])
        pour_cmd = command("pour", tool_from_flask(Tfl), gp)
    elif ph == "back":
        u = t - S["t_back"]
        th0 = TH_PRE - 5.0
        if u < 0.4:
            s = ss(u / 0.4)
            Tfl = flask_T(lerp(th0, TH_SIDE, s), lerp(S["L_pre"], S["L_side"], s))
        else:
            s = ss((u - 0.4) / 0.9)
            L_lift = lip_of(0.0, F0 + np.array([0.0, 0.0, 0.03]))
            Tfl = flask_T(TH_SIDE * (1.0 - s), lerp(S["L_side"], L_lift, s))
        pour_cmd = command("pour", tool_from_flask(Tfl), gp)
        if u >= 1.5:
            grab_T_ft_keep_upright(obs)
            S["phase"] = "lower"
            S["t_lower"] = t
    elif ph == "lower":
        u = t - S["t_lower"]
        s = ss(u / 0.8)
        F = F0 + np.array([0.0, 0.0, lerp(0.03, 0.002, s)])
        Tfl = make_T(S["R_f0"], F)
        g = gp if u < 1.0 else 0.035
        pour_cmd = command("pour", tool_from_flask(Tfl), g)
        if u >= 1.35:
            S["phase"] = "leave"
            S["t_leave"] = t
            S["T_rel"] = tool_from_flask(Tfl)
    elif ph == "leave":
        u = t - S["t_leave"]
        T = S["T_rel"].copy()
        T[:3, 3] = T[:3, 3] - T[:3, 2] * 0.10 * ss(u / 0.8)
        pour_cmd = command("pour", T, 0.035)
        if u >= 1.0:
            S["phase"] = "end"
    elif ph == "end":
        pour_cmd = command("pour", S["T_rel_end"] if "T_rel_end" in S else _leave_T(), 0.035)

    tr = S.get("t_lid_release")
    if S["phase"] == "end" and tr is not None and t - tr > 1.2:
        if S["done_at"] is None:
            S["done_at"] = t
        if t - S["done_at"] > 0.3:
            return None
    return {"pour": pour_cmd, "lid": lid_cmd}


def _leave_T():
    T = S["T_rel"].copy()
    T[:3, 3] = T[:3, 3] - T[:3, 2] * 0.10
    S["T_rel_end"] = T
    return T


def grab_T_ft_keep_upright(obs):
    """Re-measure how the flask sits in the hand (it may have slipped) and aim it upright again."""
    fl = obs["objects"]["flask"]
    Tfl = make_T(quat_to_mat(fl["quat"]), np.asarray(fl["pos"], float))
    a = obs["arms"]["pour"]
    Tt = make_T(quat_to_mat(a["tool_quat"]), np.asarray(a["tool_pos"], float))
    S["T_ft"] = np.linalg.inv(Tfl) @ Tt
    # aim for an upright flask with its original yaw
    up = Tfl[:3, 2]
    if np.dot(up, [0.0, 0.0, 1.0]) > 0.9:
        pass
