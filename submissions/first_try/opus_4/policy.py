"""Pour one agar plate: grasp flask, calibrate the pour onset off to the side (within the flame
radius, lid still on), then a short open window: lid lifted aside, flow-controlled pour, lid back.

Both arms are driven in joint space with an IK solver here (Panda modified-DH, matched to the
observation at t = 0), so every motion is a smooth, known path.
"""

import math
import numpy as np

# ----------------------------------------------------------------------------- kinematics
_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]
_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
_AL = [0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2]


def q2m(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def m2q(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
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
    return np.array(q)


def Ry_unused(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _mdh(a, d, al, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                     [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1.0]])


_c45 = math.cos(-math.pi / 4)
_s45 = math.sin(-math.pi / 4)
_RZ45 = np.array([[_c45, -_s45, 0.0], [_s45, _c45, 0.0], [0.0, 0.0, 1.0]])   # hand frame vs flange


class Arm:
    def __init__(self, base_xy, yaw_deg, limits, vmax):
        self.base = np.eye(4)
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        self.base[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        self.base[:3, 3] = [base_xy[0], base_xy[1], 0.0]
        self.lim = np.array(limits, dtype=float)
        self.vmax = np.array(vmax, dtype=float)
        self.dtool = 0.13
        self.q = None
        self.qrest = None
        # steady-state tracking bias (e.g. gravity sag of the joint servos), learned while the
        # command is still and added to the command
        self.bias = np.zeros(7)
        self.q_out = None
        self.still = 0
        self.freeze = False

    def fk(self, q):
        T = self.base.copy()
        P, Z = [], []
        for i in range(7):
            T = T @ _mdh(_A[i], _D[i], _AL[i], q[i])
            P.append(T[:3, 3].copy())
            Z.append(T[:3, 2].copy())
        pt = T[:3, 3] + T[:3, 2] * (0.107 + self.dtool)
        return pt, T[:3, :3] @ _RZ45, P, Z

    def calibrate(self, q, tool_pos):
        pt, R, _, _ = self.fk(np.zeros(7) + q)
        flange = pt - R[:, 2] * (0.107 + self.dtool)
        self.dtool = float(np.dot(np.asarray(tool_pos) - flange, R[:, 2])) - 0.107

    def solve(self, pd, Rd, iters=6, dt=0.02):
        q = self.q.copy()
        q0 = self.q.copy()
        lo, hi = self.lim[:, 0] + 0.03, self.lim[:, 1] - 0.03
        for _ in range(iters):
            pt, R, P, Z = self.fk(q)
            J = np.zeros((6, 7))
            for i in range(7):
                J[:3, i] = np.cross(Z[i], pt - P[i])
                J[3:, i] = Z[i]
            Re = Rd @ R.T
            w = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            e = np.concatenate([pd - pt, w])
            JJ = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            # null-space pull toward the rest posture keeps the elbow where it started
            Jp = J.T @ np.linalg.inv(JJ)
            dq += (np.eye(7) - Jp @ J) @ (0.05 * (self.qrest - q))
            q = np.clip(q + dq, lo, hi)
        step = 0.85 * self.vmax * dt
        dq = q - q0
        r = float(np.max(np.abs(dq) / step))
        if r > 1.0:
            dq = dq / r          # keep the direction: the arm lags along the path, not off it
        q = q0 + dq
        self.q = q
        self.still = self.still + 1 if np.max(np.abs(dq)) < 2e-4 else 0
        return q

    def output(self, q_meas):
        """command to send: the IK solution plus the learned bias."""
        if self.q_out is not None and self.still > 15 and not self.freeze:
            s = self.q_out - np.asarray(q_meas, dtype=float)
            self.bias = np.clip(self.bias + 0.1 * (s - self.bias), -0.03, 0.03)
        self.q_out = self.q + self.bias
        return self.q_out


# ----------------------------------------------------------------------------- constants
H_FLASK = 0.18
R_LIP = 0.016
GRASP_H = 0.162           # tool point height above the flask foot when grasping (neck middle)
# The flask is tipped toward +Y (lip on its +Y side): the hand ends up above the neck, pointing
# down, and the flask body points back toward the pour arm. The stream then drifts (if at all)
# along +Y, across the dish's widest chord, and falls only ~6 cm.
POUR_DX, POUR_DY = -0.005, -0.025     # pour lip, relative to the dish centre
POUR_TOOL_Z = 0.080                   # tool height while pouring (flask foot ~2.5 cm above bench)
PRE_DY = -0.115                       # waiting lip y offset from the pour lip (clear of lid hand)
PRE_TOOL_Z = 0.105
CAL_DX, CAL_DY = -0.050, -0.080       # calibration lip, relative to the dish centre
CAL_TOOL_Z = 0.135
LID_ASIDE_DY = 0.120
LID_ASIDE_DZ = 0.035
Q_DES = 19.0              # mL/s target flow
V_TARGET = 23.5           # mL to put in the dish
DCAP = 19.5               # mL per degree near onset (model)
MAX_OPEN_POUR = 3.3       # s of open time after which the pour is cut regardless
FLOW_ON = 0.15            # mL/s counted as flow
SLOW_RAMP = 5.0           # deg/s once the first trickle is seen
IN_MARGIN = 2.5           # deg below the calibrated onset while moving in

S = {}


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 - 15 * x + 6 * x * x)


class Seg:
    """Interpolates a vector from a to b over T seconds, starting at t0."""

    def __init__(self, a, b, t0, T):
        self.a, self.b = np.array(a, dtype=float), np.array(b, dtype=float)
        self.t0, self.T = t0, max(T, 1e-6)

    def at(self, t):
        return self.a + (self.b - self.a) * smooth((t - self.t0) / self.T)

    def done(self, t):
        return t >= self.t0 + self.T


def reset(info):
    S.clear()
    S["info"] = info
    a = info["arms"]
    S["arm"] = {n: Arm(a[n]["base_xy"], a[n]["base_yaw_deg"], a[n]["joint_limits_rad"],
                       a[n]["joint_speed_limit_rad_s"]) for n in ("pour", "lid")}
    S["gc_pour"] = a["pour"]["grip_at_contact_m"]
    S["gc_lid"] = a["lid"]["grip_at_contact_m"]
    lw = info["labware"]
    S["skirt"] = lw["dish"]["lid_height_m"]
    S["seat_dz"] = lw["dish"]["seated_lid_underside_above_bench_m"]
    S["dt"] = info.get("control_dt_s", 0.02)
    S["init"] = False


def log(t, msg):
    print("[policy t=%.2f] %s" % (t, msg))


# ----------------------------------------------------------------------------- flask geometry
def flask_tilt(obs):
    u = np.asarray(obs["objects"]["flask"]["up"], dtype=float)
    return math.degrees(math.acos(max(-1.0, min(1.0, u[2] / np.linalg.norm(u)))))


def _lowest_rim(c, u):
    w = np.array([0.0, 0.0, 1.0]) - u[2] * u
    nw = np.linalg.norm(w)
    if nw < 1e-6:
        return c
    return c - R_LIP * w / nw


def measured_lip(obs):
    fo = obs["objects"]["flask"]
    u = np.asarray(fo["up"], dtype=float)
    u = u / np.linalg.norm(u)
    return _lowest_rim(np.asarray(fo["pos"], dtype=float) + H_FLASK * u, u)


def pour_R(alpha_deg):
    """tool orientation for a flask tip of alpha toward +Y (hand pitched forward over the neck)."""
    return Rx(-math.radians(alpha_deg)) @ S["R0f"]


def lip_offset(alpha_deg):
    """lip - tool for tool pitch alpha, from the measured flask-in-hand transform."""
    R = pour_R(alpha_deg)
    u = R @ S["u_t"]
    return _lowest_rim(R @ S["d_t"] + H_FLASK * u, u)


def slip(alpha_deg):
    """flask tilt minus tool pitch (deg), from the in-hand transform."""
    u = pour_R(alpha_deg) @ S["u_t"]
    return math.degrees(math.acos(max(-1.0, min(1.0, u[2])))) - alpha_deg


def theta_to_alpha(theta):
    a = theta
    for _ in range(3):
        a = theta - slip(a)
    return a


def update_inhand(obs):
    ap = obs["arms"]["pour"]
    R = q2m(ap["tool_quat"])
    fo = obs["objects"]["flask"]
    d = R.T @ (np.asarray(fo["pos"], dtype=float) - np.asarray(ap["tool_pos"], dtype=float))
    u = R.T @ np.asarray(fo["up"], dtype=float)
    u = u / np.linalg.norm(u)
    if "d_t" not in S:
        S["d_t"], S["u_t"] = d, u
    else:
        k = 0.04
        S["d_t"] = (1 - k) * S["d_t"] + k * d
        uu = (1 - k) * S["u_t"] + k * u
        S["u_t"] = uu / np.linalg.norm(uu)


def lip_z_for_tool(tool_z, theta):
    return tool_z + lip_offset(theta_to_alpha(theta))[2]


# ----------------------------------------------------------------------------- pour arm commands
def pour_cmd_now(t):
    """(tool_pos, R) of the current pour-arm command; records lip / theta / alpha."""
    if S["p_mode"] == "roll":
        p = S["p_seg"].at(t)
        phi = float(S["p_aseg"].at(t)[0])
        S["p_tool"], S["p_alpha"] = p, 0.0
        return p, S["R0p"] @ Rz(phi)
    if S["p_mode"] == "tool":
        p = S["p_seg"].at(t)
        a = float(S["p_aseg"].at(t)[0])
        S["p_tool"], S["p_alpha"] = p, a
        if "d_t" in S:
            S["p_lip"] = p + lip_offset(a)
            S["p_theta"] = a + slip(a)
    else:
        L = S["p_seg"].at(t)
        th = float(S["p_aseg"].at(t)[0])
        a = theta_to_alpha(th)
        p = L - lip_offset(a)
        S["p_tool"], S["p_alpha"], S["p_lip"], S["p_theta"] = p, a, L, th
    return S["p_tool"], pour_R(S["p_alpha"])


def pour_lip_hold(L, th):
    S["p_mode"] = "lip"
    S["p_seg"], S["p_aseg"] = Seg(L, L, 0, 1), Seg([th], [th], 0, 1)


def go_lip(t, L, th, T):
    S["p_mode"] = "lip"
    S["p_seg"] = Seg(S["p_lip"], L, t, T)
    S["p_aseg"] = Seg([S["p_theta"]], [th], t, T)


def go_tool(t, p, a, T):
    S["p_mode"] = "tool"
    S["p_seg"] = Seg(S["p_tool"], p, t, T)
    S["p_aseg"] = Seg([S["p_alpha"]], [a], t, T)


def go_lid(t, p, T):
    S["l_seg"] = Seg(S["l_pos"], p, t, T)


def init(obs):
    for n in ("pour", "lid"):
        arm = S["arm"][n]
        q = np.asarray(obs["arms"][n]["q"], dtype=float)
        arm.calibrate(q, obs["arms"][n]["tool_pos"])
        arm.q = q.copy()
        arm.qrest = q.copy()
    ap, al = obs["arms"]["pour"], obs["arms"]["lid"]
    S["R0p"] = q2m(ap["tool_quat"])
    # same grasp with the hand turned half a turn about its own axis (fingers are symmetric):
    # this keeps the wrist far from its joint limits once the hand pitches over the neck
    S["R0f"] = S["R0p"] @ Rz(-math.pi)
    S["R0l"] = q2m(al["tool_quat"])
    ob = obs["objects"]
    S["flask0"] = np.asarray(ob["flask"]["pos"], dtype=float).copy()
    S["dish"] = np.asarray(ob["dish_base"]["pos"], dtype=float).copy()
    S["p_tool"] = np.asarray(ap["tool_pos"], dtype=float).copy()
    S["p_alpha"] = 0.0
    S["l_pos"] = np.asarray(al["tool_pos"], dtype=float).copy()
    S["p_grip"], S["l_grip"] = 0.035, 0.04
    # 1) turn the open hand half a turn about its axis, in place (10 cm from the flask)
    S["p_mode"] = "roll"
    S["p_seg"] = Seg(S["p_tool"], S["p_tool"], 0.0, 2.4)
    S["p_aseg"] = Seg([0.0], [-math.pi], 0.0, 2.4)
    S["p_phase"], S["p_t"] = "roll", 0.0
    # lid hand: rise (and shift a little to +Y) out of the way of the calibration pour
    S["l_phase"], S["l_t"] = "up", 0.0
    go_lid(0.0, np.array([S["l_pos"][0], S["l_pos"][1] + 0.15, 0.26]), 1.8)
    S["theta_on"] = None
    S["open_s"] = 0.0
    S["init"] = True


# ----------------------------------------------------------------------------- pour state machine
def pour_step(obs, t):
    ph = S["p_phase"]
    liq = obs["liquid"]
    flow = float(liq["flow_ml_s"])
    d = S["dish"]
    dt = S["dt"]
    nxt = None

    if ph == "roll":
        if S["p_aseg"].done(t) and t - S["p_t"] > 2.7:
            f0 = S["flask0"]
            S["p_mode"] = "tool"
            go_tool(t, np.array([f0[0], f0[1], f0[2] + GRASP_H]), 0.0, 1.3)
            nxt = "approach"
    elif ph == "approach":
        if S["p_seg"].done(t) and t - S["p_t"] > 1.5:
            S["p_grip"] = max(0.0, S["gc_pour"] - 0.005)
            nxt = "close"
    elif ph == "close":
        if t - S["p_t"] > 0.6:
            update_inhand(obs)
            p = S["p_tool"].copy()
            p[2] = 0.20
            go_tool(t, p, 0.0, 0.9)
            nxt = "lift"
    elif ph == "lift":
        update_inhand(obs)
        if S["p_seg"].done(t) and t - S["p_t"] > 1.0:
            go_tool(t, S["p_tool"], 70.0, 1.2)
            nxt = "tilt0"
    elif ph == "tilt0":
        update_inhand(obs)
        if S["p_seg"].done(t) and t - S["p_t"] > 1.35:
            cal = np.array([d[0] + CAL_DX, d[1] + CAL_DY, 0.0])
            cal[2] = lip_z_for_tool(CAL_TOOL_Z, 86.0)
            S["cal_L"] = cal
            go_lip(t, cal, 70.0, 1.8)
            nxt = "tocal"
    elif ph == "tocal":
        update_inhand(obs)
        if S["p_seg"].done(t) and t - S["p_t"] > 2.0:
            S["sweep_th"] = S["p_theta"]
            nxt = "sweep"
    elif ph == "sweep":
        update_inhand(obs)
        th = S["sweep_th"]
        th += (6.0 if th < 82.0 else 2.0) * dt
        S["sweep_th"] = th
        pour_lip_hold(S["cal_L"], th)
        if flow > FLOW_ON:
            S["theta_on"] = flask_tilt(obs)
            log(t, "flow onset at tilt %.2f deg, flask %.1f mL (cmd %.2f)"
                % (S["theta_on"], float(liq["flask_ml"]), th))
            S["bo_th"] = th
            nxt = "backoff"
        elif th > 104.0:
            S["theta_on"] = 89.0
            log(t, "no flow seen up to 104 deg; assuming onset 89")
            S["bo_th"] = th
            nxt = "backoff"
    elif ph == "backoff":
        update_inhand(obs)
        tgt = S["theta_on"] - 5.0
        S["bo_th"] = max(tgt, S["bo_th"] - 30.0 * dt)
        pour_lip_hold(S["cal_L"], S["bo_th"])
        if S["bo_th"] <= tgt and flow <= 1e-6 and t - S["p_t"] > 0.6:
            L = np.array([d[0] + POUR_DX, d[1] + POUR_DY + PRE_DY, 0.0])
            L[2] = lip_z_for_tool(PRE_TOOL_Z, S["theta_on"] - 5.0)
            S["pre_L"] = L
            go_lip(t, L, S["theta_on"] - 5.0, 1.2)
            nxt = "topre"
    elif ph == "topre":
        update_inhand(obs)
        if S["p_seg"].done(t) and t - S["p_t"] > 1.4:
            nxt = "ready"
    elif ph == "ready":
        update_inhand(obs)
        lt = np.asarray(obs["arms"]["lid"]["tool_pos"], dtype=float)
        if S["l_phase"] == "aside" and lt[1] > d[1] + 0.05:
            L = np.array([d[0] + POUR_DX, d[1] + POUR_DY, 0.0])
            L[2] = lip_z_for_tool(POUR_TOOL_Z, S["theta_on"] - 1.0)
            S["pour_L"] = L
            go_lip(t, L, S["theta_on"] - IN_MARGIN, 0.45)
            nxt = "in"
    elif ph == "in":
        update_inhand(obs)
        arrived = np.linalg.norm(measured_lip(obs) - S["pour_L"]) < 0.003
        if S["p_seg"].done(t) and (arrived or t - S["p_t"] > 0.65):
            log(t, "lip at %s, target %s" % (np.round(measured_lip(obs), 4), np.round(S["pour_L"], 4)))
            S["V_start"] = float(liq["flask_ml"])
            S["spill_start"] = float(liq["spilled_ml"])
            S["pth"] = S["p_theta"]
            S["pmode"] = "ramp"
            log(t, "pour start, open %.2f s" % S["open_s"])
            nxt = "pour"
    elif ph == "pour":
        update_inhand(obs)
        poured = S["V_start"] - float(liq["flask_ml"])
        spill = float(liq["spilled_ml"]) - S["spill_start"]
        th = S["pth"]
        # flow trend (filtered derivative), to anticipate a sluggish response
        df = (flow - S.get("flow_prev", flow)) / dt
        S["flow_prev"] = flow
        S["dflow"] = 0.7 * S.get("dflow", 0.0) + 0.3 * df
        q_pred = flow + max(-0.5 * Q_DES, min(0.5 * Q_DES, 0.25 * S["dflow"]))
        if S["pmode"] == "ramp":            # fast, up to the first trickle
            th += 10.0 * dt
            if flow > 0.5:
                S["pmode"] = "slow"
        elif S["pmode"] == "slow":          # gently, until the flow builds up
            th += SLOW_RAMP * dt
            if q_pred >= 0.7 * Q_DES:
                S["pmode"] = "ctl"
        else:
            w = Q_DES / DCAP + 0.15 * (Q_DES - q_pred)
            th += max(-8.0, min(4.0, w)) * dt
        th = min(th, S["theta_on"] + 15.0)
        S["pth"] = th
        pour_lip_hold(S["pour_L"], th)
        lead = min(3.5, 0.12 * flow)       # what still leaves while tipping back
        if (poured - spill) + lead >= V_TARGET or S["open_s"] > MAX_OPEN_POUR:
            log(t, "stop pour: poured %.2f spilled %.2f flow %.1f dish %.2f open %.2f"
                % (poured, spill, flow, float(liq["dish_ml"]), S["open_s"]))
            # tip back fast, lifting the lip a little so the foot stays clear of the bench
            th_stop = S["theta_on"] - 4.0
            S["p_mode"] = "lip"
            S["p_seg"] = Seg(S["pour_L"], S["pour_L"] + np.array([0.0, 0.0, 0.02]), t, 0.15)
            S["p_aseg"] = Seg([th], [th_stop], t, max(0.06, (th - th_stop) / 45.0))
            nxt = "stop"
    elif ph == "stop":
        update_inhand(obs)
        # leave only once nothing flows any more (agar must leave within the flame radius)
        if t - S["p_t"] > 0.1 and (flow <= 1e-6 or t - S["p_t"] > 0.6):
            L = S["pre_L"].copy()
            L[2] = S["pour_L"][2] + 0.05
            go_lip(t, L, S["theta_on"] - 12.0, 0.55)
            nxt = "retract"
    elif ph == "retract":
        if S["p_seg"].done(t) and t - S["p_t"] > 0.5:
            f0 = S["flask0"]
            p = S["p_tool"].copy()
            p[0], p[2] = f0[0], 0.20
            go_tool(t, p, S["p_alpha"], 1.3)
            nxt = "home1"
    elif ph == "home1":
        if S["p_seg"].done(t) and t - S["p_t"] > 1.4:
            f0 = S["flask0"]
            go_tool(t, np.array([f0[0], f0[1], 0.20]), S["p_alpha"], 1.2)
            nxt = "home2"
    elif ph == "home2":
        if S["p_seg"].done(t) and t - S["p_t"] > 1.3:
            # pitch that makes the flask axis vertical, from the in-hand transform
            u0 = S["R0f"] @ S["u_t"]
            a_up = -math.degrees(math.atan2(u0[1], u0[2]))
            a_up = max(-15.0, min(15.0, a_up))
            S["a_up"] = a_up
            go_tool(t, S["p_tool"], a_up, 2.0)
            nxt = "untilt"
    elif ph == "untilt":
        if S["p_seg"].done(t) and t - S["p_t"] > 2.2:
            fz = float(obs["objects"]["flask"]["pos"][2])
            p = S["p_tool"].copy()
            p[2] -= fz - 0.002          # set the foot down to 2 mm above the bench
            go_tool(t, p, S["a_up"], 1.4)
            nxt = "lower"
    elif ph == "lower":
        fz = float(obs["objects"]["flask"]["pos"][2])
        if S["p_seg"].done(t) and (t - S["p_t"] > 1.7 or fz < 0.003):
            S["p_grip"] = 0.035
            nxt = "release"
    elif ph == "release":
        if t - S["p_t"] > 0.6:
            p = S["p_tool"].copy()
            p[1] -= 0.10
            go_tool(t, p, S["a_up"], 1.0)
            nxt = "back"
    elif ph == "back":
        if S["p_seg"].done(t) and t - S["p_t"] > 1.1:
            nxt = "done"

    if nxt is not None:
        S["p_phase"], S["p_t"] = nxt, t
        log(t, "pour -> %s" % nxt)

    # safety: flow where none is planned -> tip back at once
    if S["p_phase"] in ("tilt0", "tocal", "topre", "ready", "in") and flow > FLOW_ON:
        if not S.get("warned"):
            log(t, "unexpected flow in phase %s; tipping back" % S["p_phase"])
            S["warned"] = True
        # keep moving along the planned path but tip back
        if S["p_mode"] == "lip":
            th = max(S["p_theta"] - 30.0 * dt, 40.0)
            S["p_aseg"] = Seg([th], [th], 0, 1)
        elif S["p_mode"] == "tool":
            a = max(S["p_alpha"] - 30.0 * dt, 0.0)
            S["p_aseg"] = Seg([a], [a], 0, 1)
        if S["theta_on"] is not None:
            S["theta_on"] = min(S["theta_on"], flask_tilt(obs))


# ----------------------------------------------------------------------------- lid state machine
def lid_step(obs, t):
    ph = S["l_phase"]
    d = S["dish"]
    lid = np.asarray(obs["objects"]["dish_lid"]["pos"], dtype=float)
    lt = np.asarray(obs["arms"]["lid"]["tool_pos"], dtype=float)
    nxt = None

    if ph == "up":
        if S["l_seg"].done(t) and (S["p_phase"] == "ready" or
                                   (S["p_phase"] == "topre" and t - S["p_t"] > 0.7)):
            S["grasp_z"] = lid[2] + 0.90 * S["skirt"]
            go_lid(t, np.array([lid[0], lid[1], S["grasp_z"] + 0.03]), 1.3)
            nxt = "down1"
    elif ph == "down1":
        if S["l_seg"].done(t) and t - S["l_t"] > 1.6:
            go_lid(t, np.array([lid[0], lid[1], S["grasp_z"]]), 0.6)
            nxt = "down2"
    elif ph == "down2":
        if S["l_seg"].done(t) and t - S["l_t"] > 0.7:
            S["l_grip"] = S["gc_lid"] - 0.004
            nxt = "grip"
    elif ph == "grip":
        if t - S["l_t"] > 0.45:
            S["l_lift0"] = S["l_pos"].copy()
            S["seat_z"] = d[2] + S["seat_dz"]
            go_lid(t, S["l_pos"] + np.array([0.0, 0.0, 0.02]), 0.15)
            log(t, "lid lift")
            nxt = "lift"
    elif ph == "lift":
        # go sideways only once the skirt is clear of the base rim
        if S["l_seg"].done(t) and t - S["l_t"] > 0.3 and lid[2] < S["seat_z"] + 0.004 \
                and S.get("regrasps", 0) < 2:
            # the lid did not come up with the hand: put the hand back and grip again
            S["regrasps"] = S.get("regrasps", 0) + 1
            log(t, "lid not lifted (z %.4f); regrasp" % lid[2])
            S["l_grip"] = 0.04
            go_lid(t, np.array([lid[0], lid[1], lid[2] + 0.90 * S["skirt"]]), 0.4)
            nxt = "down2"
        elif S["l_seg"].done(t) and (lid[2] > S["seat_z"] + 0.011 or t - S["l_t"] > 0.5):
            p = np.array([d[0], d[1] + LID_ASIDE_DY, S["l_lift0"][2] + 0.02 + LID_ASIDE_DZ])
            go_lid(t, p, 0.5)
            nxt = "aside"
    elif ph == "aside":
        off = lt - lid       # tool relative to the lid while carrying it
        S["l_off"] = off if "l_off" not in S else 0.9 * S["l_off"] + 0.1 * off
        if S["l_seg"].done(t) and S["p_phase"] in ("retract", "home1", "home2", "untilt",
                                                   "lower", "release", "back", "done"):
            if measured_lip(obs)[1] < d[1] + POUR_DY - 0.025:
                S["corr"] = np.zeros(2)
                tgt = np.array([d[0] + S["l_off"][0], d[1] + S["l_off"][1],
                                S["seat_z"] + S["l_off"][2] + 0.010])
                go_lid(t, tgt, 0.5)
                nxt = "return"
    elif ph == "return":
        if S["l_seg"].done(t):
            nxt = "hover"
    elif ph == "hover":
        # correct the lid's xy against the dish's, by measured positions, once it has stopped
        # trailing the command
        e = d[:2] - lid[:2]
        v = np.linalg.norm(lid - S.get("lid_prev", lid)) / S["dt"]
        lag = np.linalg.norm(S["l_seg"].b - lt)
        settled = v < 0.02 and (lag < 0.004 or t - S["l_t"] > 0.25)
        if settled:
            S["corr"] = np.clip(S["corr"] + 6.0 * S["dt"] * e, -0.006, 0.006)
        b = S["l_seg"].b
        S["l_seg"].b = np.array([d[0] + S["l_off"][0] + S["corr"][0],
                                 d[1] + S["l_off"][1] + S["corr"][1], b[2]])
        if (settled and np.linalg.norm(e) < 0.0007 and t - S["l_t"] > 0.06) or t - S["l_t"] > 0.6:
            tgt = S["l_seg"].b.copy()
            tgt[2] = S["seat_z"] + S["l_off"][2] - 0.0005
            go_lid(t, tgt, 0.15)
            nxt = "descend"
    elif ph == "descend":
        e = np.linalg.norm(d[:2] - lid[:2])
        near = e < 0.001 and lid[2] - S["seat_z"] < 0.004
        if S["l_seg"].done(t) and (bool(obs["lid_seated"]) or t - S["l_t"] > 0.4):
            if bool(obs["lid_seated"]) or near:
                S["l_grip"] = 0.04
                log(t, "lid seated, total open %.2f s" % S["open_s"])
                nxt = "open"
            else:
                log(t, "lid not seated (lid %s dish %s); retry" % (np.round(lid, 4), np.round(d, 4)))
                tgt = S["l_pos"].copy()
                tgt[2] = S["seat_z"] + S["l_off"][2] + 0.006
                go_lid(t, tgt, 0.15)
                nxt = "hover"
    elif ph == "open":
        if t - S["l_t"] > 0.35:
            go_lid(t, S["l_pos"] + np.array([0.0, 0.0, 0.06]), 0.6)
            nxt = "away1"
    elif ph == "away1":
        if S["l_seg"].done(t):
            go_lid(t, np.array([d[0], d[1] + 0.15, 0.22]), 1.2)
            nxt = "away"
    elif ph == "away":
        if S["l_seg"].done(t):
            nxt = "done"

    S["lid_prev"] = lid
    if nxt is not None:
        S["l_phase"], S["l_t"] = nxt, t
        log(t, "lid -> %s" % nxt)


# ----------------------------------------------------------------------------- act
def act(obs):
    t = float(obs["t"])
    if not S.get("init"):
        init(obs)
    if not bool(obs["lid_seated"]):
        S["open_s"] += S["dt"]

    pour_step(obs, t)
    lid_step(obs, t)

    if S["p_phase"] == "done" and S["l_phase"] == "done":
        return None

    p, R = pour_cmd_now(t)
    ap, al = S["arm"]["pour"], S["arm"]["lid"]
    ap.solve(p, R)
    S["l_pos"] = S["l_seg"].at(t)
    al.solve(S["l_pos"], S["R0l"])
    # no bias learning while pressing on something (the reading would be contact, not sag)
    ap.freeze = S["p_phase"] in ("approach", "close", "lower", "release")
    al.freeze = S["l_phase"] in ("down2", "grip", "lift", "descend", "open")
    qp = ap.output(obs["arms"]["pour"]["q"])
    ql = al.output(obs["arms"]["lid"]["q"])
    return {"pour": {"q": [float(v) for v in qp], "grip": float(S["p_grip"])},
            "lid": {"q": [float(v) for v in ql], "grip": float(S["l_grip"])}}
