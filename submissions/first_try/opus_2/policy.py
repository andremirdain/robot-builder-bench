"""Pour one agar plate with two Panda arms.

Both arms are driven in joint space by an own inverse kinematics (Panda DH model, checked against
the first observation).  The pour arm grips the flask neck, lifts it, spins the hand 60 deg about
the flask axis (so that, tipped, the hand sits above the neck instead of beside it) and carries the
flask, tipped to 66 deg (far below the ~89 deg pour angle), to a waiting pose on the +X side of the
dish while the lid is still on.  Within the 5 s open window: the lid goes straight up (its rim is
2 mm from the lamp), then up and towards -X/+Y out of the pour's way; the flask moves in as fast
as the measured lid-hand position allows, its lip 8.8 cm from the flame; it tips until agar flows;
the flow is regulated on the measured flow rate; the tilt is taken back when ~22.8 mL has left;
once nothing flows the flask backs out to +X while the lid comes back (gated on the measured hand
positions) and is lowered onto its base with its xy servoed on the measured lid/base poses.
Finally the flask is put back upright where it stood and released, and both hands withdraw.
"""

import math
import numpy as np

# ----------------------------------------------------------------------------- kinematics
DH = [(0, 0.333, 0), (0, 0, -math.pi / 2), (0, 0.316, math.pi / 2), (0.0825, 0, math.pi / 2),
      (-0.0825, 0.384, -math.pi / 2), (0, 0, math.pi / 2), (0.088, 0, math.pi / 2)]
QLO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
QHI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
DTOOL = {"pour": 0.1334, "lid": 0.1304}   # flange -> tool point, fitted to the first observation


def _T(a, d, al, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def _rotz4(t):
    c, s = math.cos(t), math.sin(t)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def frames(q, arm):
    """All DH frames of an arm (base, joints 1..7, hand base, tool point)."""
    M = _rotz4(math.radians(arm["yaw"]))
    M[:3, 3] = [arm["base"][0], arm["base"][1], 0.0]
    Fs = [M.copy()]
    for (a, d, al), th in zip(DH, q):
        M = M @ _T(a, d, al, th)
        Fs.append(M.copy())
    M = M @ _T(0, 0.107, 0, 0) @ _rotz4(-math.pi / 4)
    Fs.append(M.copy())
    E = M.copy()
    E[:3, 3] = M[:3, 3] + M[:3, 2] * arm["dtool"]
    Fs.append(E)
    return Fs


def rot_err(Rd, R):
    E = Rd @ R.T
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
    c = (np.trace(E) - 1) / 2
    s = np.linalg.norm(v)
    if s < 1e-12:
        return v
    return v / s * math.atan2(s, c)


def ik(q0, pd, Rd, arm, qref, iters=6, wnull=0.05):
    q = np.array(q0, float)
    lo = arm["qlo"]
    hi = arm["qhi"]
    for _ in range(iters):
        Fs = frames(q, arm)
        p = Fs[-1][:3, 3]
        J = np.zeros((6, 7))
        for i in range(7):
            z = Fs[i + 1][:3, 2]
            J[:3, i] = np.cross(z, p - Fs[i + 1][:3, 3])
            J[3:, i] = z
        e = np.concatenate([pd - p, rot_err(Rd, Fs[-1][:3, :3])])
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6))
        dq = Jp @ e
        g = (qref - q) / ((hi - lo) / 2) ** 2
        # keep clear of the joint limits (stronger push near them)
        g += 0.02 / np.maximum(q - lo, 0.02) ** 2 - 0.02 / np.maximum(hi - q, 0.02) ** 2
        dq += (np.eye(7) - Jp @ J) @ (wnull * g)
        n = np.max(np.abs(dq))
        if n > 0.3:
            dq *= 0.3 / n
        q = np.clip(q + dq, lo + 0.01, hi - 0.01)
    return q


def quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 - 15 * x + 6 * x * x)      # quintic: zero speed and acceleration at ends


def lerp(a, b, s):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * s


# ----------------------------------------------------------------------------- parameters
PHI = math.radians(60.0)     # spin of the hand about the flask axis: hand ends above the neck
TH_WAIT = 66.0               # tilt (deg) at the waiting pose, far below the pour angle (~89 deg)
TH_IN = 84.0                 # tilt reached when the lip arrives over the dish
RAMP_DEG_S = 30.0            # then tip further at this rate ...
TH_SLOW = 200.0               # ... and slower from here on, until agar flows
RAMP_SLOW = 12.0
BACKOFF = 2.0                # tilt given back when the flow is first seen (it lags the tilt)
KP_FLOW = 1.0                # deg/s per mL/s
KD_FLOW = 0.08               # deg/s per mL/s^2
RATE_UP = 12.0
TAIL_S = 0.12                # flow still to come after the stop, in seconds of current flow
TH_MAX = 104.0               # never tip further than this
LIP_FLAME_MAX = 0.095        # ... moved out to at most this if agar lands outside the dish
LIP_FLAME = 0.088            # horizontal lip-to-flame distance while pouring (limit 0.10)
TOOL_Z_POUR = 0.085          # tool point height while pouring (hand clears the dish rim)
WAIT_DX = 0.095              # waiting pose is this much further +X than the pour pose
WAIT_DZ = 0.045
V_TARGET = 22.8              # mL to let out of the flask
Q_HI, Q_LO = 24.0, 11.0      # target flow rates, mL/s
SLOW_ML = 7.5                # switch to the low rate this many mL before the end
LID_ABOVE = 0.062            # lid comes back over its seat this high (lid bottom 1 cm over the lamp)
LID_UP1 = 0.070              # straight lift of the lid first (clears the 6 cm lamp)
LID_DX = -0.100              # then towards the flame ...
LID_DY = 0.15                # ... and to +Y (the pour arm's forearm passes on the -Y side) ...
LID_UP2 = 0.135              # ... and up: lid hand clear of the pour hand, lid 9 cm over the flame
T_OPEN = 6.0                 # when the lid starts to come off

S = {}


def reset(info):
    S.clear()
    S["info"] = info
    S["dt"] = info.get("control_dt_s", 0.02)
    a = info["arms"]
    S["arms"] = {}
    for name in ("pour", "lid"):
        lo, hi = QLO.copy(), QHI.copy()
        if name == "pour":
            lo[6] = -1.2               # joint 7: keep well away from the lower limit
        S["arms"][name] = dict(base=tuple(a[name]["base_xy"]), yaw=float(a[name]["base_yaw_deg"]),
                               dtool=DTOOL[name], qlo=lo, qhi=hi,
                               vmax=np.array(a[name].get("joint_speed_limit_rad_s", [2.175] * 7)))
    S["pour_contact"] = a["pour"]["grip_at_contact_m"]
    S["lid_contact"] = a["lid"]["grip_at_contact_m"]
    lw = info["labware"]
    S["H"] = lw["flask"]["height_m"]
    S["r_lip"] = lw["flask"]["neck_inner_radius_m"]
    S["lid_h"] = lw["dish"]["lid_height_m"]
    S["base_h"] = lw["dish"]["base_height_m"]
    S["flask_R"] = lw["flask"]["base_radius_m"]


# ----------------------------------------------------------------------------- helpers
def lip_dir(u):
    d = np.array([0.0, 0.0, -1.0]) + u[2] * u
    n = np.linalg.norm(d)
    if n < 1e-6:
        return np.array([-1.0, 0.0, 0.0])
    return d / n


def flask_lip(pos, u):
    return pos + S["H"] * u + S["r_lip"] * lip_dir(u)


def pour_R(th_deg, phi):
    return Ry(-math.radians(th_deg)) @ Rz(phi) @ S["Rg"]


def tool_for_lip(lip, R):
    """Tool position that puts the flask lip at `lip` with hand rotation R."""
    pf, uf = S["pf"], S["uf"]
    u = R @ uf
    return lip - R @ pf - S["H"] * u - S["r_lip"] * lip_dir(u)


def foot_low_z(tool, R):
    """Lowest point of the flask foot rim for a tool pose."""
    pf, uf = S["pf"], S["uf"]
    u = R @ uf
    foot = tool + R @ pf
    s = math.sqrt(max(0.0, 1 - u[2] ** 2))
    return foot[2] - S["flask_R"] * s


def pour_pose(th_deg, lip_xy, tool_z_min):
    """Hand pose for a tilt with the lip over lip_xy, tool no lower than needed."""
    R = pour_R(th_deg, PHI)
    lip = np.array([lip_xy[0], lip_xy[1], 0.0])
    p = tool_for_lip(lip, R)
    z = tool_z_min
    # flask foot must stay 2 cm above the bench
    p[2] = z
    fl = foot_low_z(p, R)
    if fl < 0.02:
        p[2] += 0.02 - fl
    return p, R


def command(name, pd, Rd, iters=6):
    arm = S["arms"][name]
    q = ik(S["qc"][name], pd, Rd, arm, S["qref"][name], iters=iters)
    dq = q - S["qc"][name]
    lim = 0.75 * arm["vmax"] * S["dt"]
    k = np.max(np.abs(dq) / lim)
    if k > 1.0:
        dq = dq / k                   # scale uniformly: keeps the direction of the motion
    S["qc"][name] = S["qc"][name] + dq
    return S["qc"][name]


# ----------------------------------------------------------------------------- policy
def act(obs):
    try:
        return _act(obs)
    except Exception as exc:          # never crash the episode: hold the last commands
        print("policy error:", repr(exc))
        if "qc" not in S:
            return None
        return {"pour": {"q": S["qc"]["pour"], "grip": S.get("last_grip_pour", 0.035)},
                "lid": {"q": S["qc"]["lid"], "grip": S.get("last_grip_lid", 0.04)}}


def _act(obs):
    t = float(obs["t"])
    o = obs["objects"]
    liq = obs["liquid"]
    if "qc" not in S:
        init(obs)
    # ---------------- measure the grasp (flask in hand) once lifted, keep it updated gently
    tp = np.asarray(obs["arms"]["pour"]["tool_pos"], float)
    tR = quat2mat(obs["arms"]["pour"]["tool_quat"])
    fpos = np.asarray(o["flask"]["pos"], float)
    fup = np.asarray(o["flask"]["up"], float)
    if S.get("grasped"):
        pf = tR.T @ (fpos - tp)
        uf = tR.T @ fup
        if "pf" not in S:
            S["pf"], S["uf"] = pf, uf / np.linalg.norm(uf)
        elif S["track_grasp"]:
            a = 0.05
            S["pf"] = (1 - a) * S["pf"] + a * pf
            uf = (1 - a) * S["uf"] + a * uf
            S["uf"] = uf / np.linalg.norm(uf)

    poured = S["ml0"] - float(liq["flask_ml"])
    flow_raw = max(0.0, float(liq["flow_ml_s"]))
    S["flow_f"] = flow_raw if "flow_f" not in S else 0.6 * S["flow_f"] + 0.4 * flow_raw
    S["flow_raw"] = flow_raw
    flow = S["flow_f"]
    lip_now = flask_lip(fpos, fup)
    S["lip_now"] = lip_now

    out_pour = pour_step(t, obs, poured, flow)
    out_lid = lid_step(t, obs)
    if out_pour is None and out_lid is None:
        return None
    res = {}
    if out_pour is not None:
        res["pour"] = out_pour
        S["last_grip_pour"] = out_pour["grip"]
    if out_lid is not None:
        res["lid"] = out_lid
        S["last_grip_lid"] = out_lid["grip"]
    if S.get("finished_at") is not None and t > S["finished_at"]:
        return None
    return res


def init(obs):
    S["qc"] = {}
    S["qref"] = {}
    for name in ("pour", "lid"):
        q = np.asarray(obs["arms"][name]["q"], float)
        S["qc"][name] = q.copy()
        S["qref"][name] = q.copy()
        # self-calibrate the tool offset along the tool axis
        arm = S["arms"][name]
        F = frames(q, arm)[-1]
        err = np.asarray(obs["arms"][name]["tool_pos"], float) - F[:3, 3]
        arm["dtool"] += float(err @ F[:3, 2])
    o = obs["objects"]
    S["ml0"] = float(obs["liquid"]["flask_ml"])
    S["flame"] = np.asarray(o["flame"], float)
    S["flask0"] = np.asarray(o["flask"]["pos"], float)
    S["dish0"] = np.asarray(o["dish_base"]["pos"], float)
    S["lid0"] = np.asarray(o["dish_lid"]["pos"], float)
    S["p_start"] = np.asarray(obs["arms"]["pour"]["tool_pos"], float)
    S["R_start"] = quat2mat(obs["arms"]["pour"]["tool_quat"])
    S["l_start"] = np.asarray(obs["arms"]["lid"]["tool_pos"], float)
    S["Rl"] = np.diag([-1.0, 1.0, -1.0])
    S["track_grasp"] = False
    S["phase"] = "approach"
    S["lphase"] = "descend"
    S["finished_at"] = None
    # null-space reference posture for the pour arm: the start posture, then a posture
    # suited to the pour pose (set when the waiting pose is planned)
    # pour lip target: on the dish's far side of the flame, LIP_FLAME from the flame
    d = S["dish0"][:2]
    f = S["flame"][:2]
    dy = d[1] - f[1]
    S["lip_xy"] = np.array([f[0] + math.sqrt(max(LIP_FLAME ** 2 - dy * dy, 1e-6)), d[1]])
    S["neck_z"] = S["p_start"][2] - S["flask0"][2]     # grip height above the flask foot


# ---------------------------------------------------------------- pour arm
def pour_step(t, obs, poured, flow):
    ph = S["phase"]
    grip_closed = S["pour_contact"] - 0.006
    g_open = 0.035
    p0 = S["p_start"]
    neck = np.array([S["flask0"][0], S["flask0"][1], S["flask0"][2] + S["neck_z"]])
    if ph == "approach":            # 0 .. 1.6 s: slide the open hand around the neck
        s = smooth(t / 1.5)
        pd = lerp(p0, neck, s)
        q = command("pour", pd, S["R_start"])
        if t >= 1.6:
            S["phase"] = "close"
        return {"q": q, "grip": g_open}
    if ph == "close":               # 1.6 .. 2.2 s
        q = command("pour", neck, S["R_start"])
        if t >= 2.2:
            S["phase"] = "lift"
            S["t_ph"] = t
        return {"q": q, "grip": grip_closed}
    if ph == "lift":                # 2.2 .. 3.0 s: lift 4 cm
        s = smooth((t - S["t_ph"]) / 0.8)
        pd = neck + np.array([0.015 * s, 0, 0.04 * s])
        q = command("pour", pd, S["R_start"])
        if t - S["t_ph"] >= 0.9:
            S["grasped"] = True
            S["phase"] = "plan_wait"
        return {"q": q, "grip": grip_closed}
    if ph == "plan_wait":
        # grasp now measured (S["pf"], S["uf"]): plan the waiting and pour poses
        S["Rg"] = quat2mat(obs["arms"]["pour"]["tool_quat"])
        S["Rg"] = S["R_start"]     # commanded orientation (measured one differs only by lag)
        S["lifted"] = np.asarray(obs["arms"]["pour"]["tool_pos"], float)
        S["lifted"] = neck + np.array([0.015, 0, 0.04])
        S["track_grasp"] = True
        pw, Rw = pour_pose(TH_WAIT, S["lip_xy"], TOOL_Z_POUR)
        pw = pw + np.array([WAIT_DX, 0.0, WAIT_DZ])
        S["pw"], S["Rw"] = pw, Rw
        S["phase"] = "to_wait"
        S["t_ph"] = t
        ph = "to_wait"
    if ph == "to_wait":             # ~3 .. 6 s: carry the flask, tipping it to TH_WAIT
        x = (t - S["t_ph"]) / 2.8
        s = smooth(x)
        # spin the hand first (narrows it along X, away from the lid arm), then carry and tip
        phi = PHI * smooth(x / 0.5)
        th = TH_WAIT * smooth((x - 0.15) / 0.85)
        sp = smooth((x - 0.3) / 0.7)
        R = Ry(-math.radians(th)) @ Rz(phi) @ S["Rg"]
        pd = lerp(S["lifted"], S["pw"], sp)
        pd = pd + np.array([0, 0, 0.03 * math.sin(math.pi * sp)])
        q = command("pour", pd, R)
        if t >= T_OPEN and s >= 1.0:
            S["phase"] = "move_in"
            S["t_ph"] = t
            S["mprog"] = 0.0
            S["th"] = TH_WAIT
        return {"q": q, "grip": grip_closed}
    if ph in ("move_in", "ramp", "flow"):
        dt = S["dt"]
        off = np.array([WAIT_DX, 0.0, WAIT_DZ])
        # --- move in, but only as fast as the lid hand gets out of the way (measured)
        prog = S["mprog"]
        if prog < 1.0:
            nxt = min(1.0, prog + dt / 0.5)
            th_n = S["th"] if ph != "move_in" else TH_WAIT + (TH_IN - TH_WAIT) * smooth(nxt)
            pp, R = pour_pose(th_n, S["lip_xy"], TOOL_Z_POUR)
            pd = pp + (1 - smooth(nxt)) * off
            lt = np.asarray(obs["arms"]["lid"]["tool_pos"], float)
            lR = quat2mat(obs["arms"]["lid"]["tool_quat"])
            lid_xmax = hand_xrange(lt, lR)[1]
            if hand_xrange(pd, R)[0] > lid_xmax + 0.03 or hand_gap(pd, R, lt, lR, 0.02):
                prog = nxt
            S["mprog"] = prog
        th = S["th"]
        if ph == "move_in":
            th = TH_WAIT + (TH_IN - TH_WAIT) * smooth(prog)
            if prog >= 1.0:
                S["phase"] = ph = "ramp"
        elif ph == "ramp":
            th += (RAMP_DEG_S if th < TH_SLOW else RAMP_SLOW) * dt
        else:
            qt = Q_HI if poured < V_TARGET - SLOW_ML else Q_LO
            dq = (flow - S.get("flow_prev", flow)) / dt
            S["dflow"] = 0.7 * S.get("dflow", 0.0) + 0.3 * dq
            rate = KP_FLOW * (qt - flow) - KD_FLOW * S["dflow"]
            rate = min(RATE_UP, max(-40.0, rate))
            th += rate * dt
        S["flow_prev"] = flow
        if ph != "flow" and (S["flow_raw"] > 0.3 or poured > 0.3):
            S["phase"] = ph = "flow"
            S["th_flow"] = th
            th -= BACKOFF
        th = min(th, TH_MAX)
        S["th"] = th
        # agar landing outside the dish means the stream carries towards the flame: move the
        # lip back (+X), but never past LIP_FLAME_MAX from the flame
        spill = float(obs["liquid"]["spilled_ml"])
        if "spill0" not in S:
            S["spill0"] = spill
        sr = (spill - S.get("spill_prev", spill)) / dt
        S["spill_prev"] = spill
        S["spill_rate"] = 0.7 * S.get("spill_rate", 0.0) + 0.3 * sr
        if ph == "flow" and S["spill_rate"] > 0.15 * max(flow, 1.0) and spill - S["spill0"] > 0.1:
            S["lip_shift"] = min(LIP_FLAME_MAX - LIP_FLAME, S.get("lip_shift", 0.0) + 0.08 * dt)
        # lip correction: keep the measured lip on target (grasp may slip a little)
        corr = S.get("lip_corr", np.zeros(2))
        if ph == "flow" and prog >= 1.0:
            e = S["lip_xy"] + np.array([S.get("lip_shift", 0.0), 0.0]) - S["lip_now"][:2]
            S["lip_corr"] = corr = np.clip(corr + 0.04 * e, -0.006, 0.006)
        pp, R = pour_pose(th, S["lip_xy"] + corr + np.array([S.get("lip_shift", 0.0), 0.0]), TOOL_Z_POUR)
        pd = pp + (1 - smooth(prog)) * off
        q = command("pour", pd, R, iters=8)
        tail = max(flow, 0.0) * TAIL_S
        t_open = t - T_OPEN
        if "t_inpos" not in S and prog >= 1.0:
            S["t_inpos"] = t_open
        # time the closing will take, judged from how long the opening took (tracking lag)
        close_est = 1.25 + 3.0 * max(0.0, S.get("t_inpos", 0.78) - 0.78)
        t_end = t_open + close_est
        if ph == "flow" and (poured + tail >= V_TARGET or (t_end > 4.45 and poured + tail >= 20.8)
                             or t_end > 4.7):
            S["phase"] = "untilt"
            S["t_ph"] = t
            S["th_stop"] = th
        elif t_end > 4.8:          # never flowed: give up rather than keep the dish open
            S["phase"] = "untilt"
            S["t_ph"] = t
            S["th_stop"] = th
        return {"q": q, "grip": grip_closed}
    if ph == "untilt":              # take the tilt back fast; back out to +X once nothing flows
        dt = S["dt"]
        tau = t - S["t_ph"]
        th = max(TH_WAIT, S["th_stop"] - 100.0 * tau)
        S["th"] = th
        if S["flow_raw"] <= 1e-6:
            S["dry"] = S.get("dry", 0) + 1
        else:
            S["dry"] = 0
        rprog = S.get("rprog", 0.0)
        if (S["dry"] >= 2 and tau > 0.06) or S.get("dry_seen") or tau > 0.8:
            S["dry_seen"] = True
            rprog = min(1.0, rprog + dt / 0.38)
        else:
            # still dribbling: creep out only while the lip stays well inside the flame radius
            nxt = min(1.0, rprog + dt / 0.38)
            lt_ = S["lip_xy"] + S.get("lip_corr", np.zeros(2)) + np.array([S.get("lip_shift", 0.0), 0.0])
            lip_next = lt_[0] + smooth(nxt) * WAIT_DX            # commanded lip x after the step
            dfl = math.hypot(lip_next - S["flame"][0], lt_[1] - S["flame"][1])
            if dfl < 0.094:
                rprog = nxt
        S["rprog"] = rprog
        S["pour_leaving"] = rprog > 0.0
        pp, R = pour_pose(th, S["lip_xy"] + S.get("lip_corr", np.zeros(2)) + np.array([S.get("lip_shift", 0.0), 0.0]),
                          TOOL_Z_POUR)
        pd = pp + smooth(rprog) * np.array([WAIT_DX, 0, WAIT_DZ])
        q = command("pour", pd, R, iters=8)
        if rprog >= 1.0 and th <= TH_WAIT + 1e-6:
            S["phase"] = "home"
            S["t_ph"] = t
            S["p_out"] = pd
            S["th_out"] = th
            S["track_grasp"] = False
        return {"q": q, "grip": grip_closed}
    if ph == "home":                # carry the flask back upright above its place
        if S["lphase"] != "done":          # wait until the lid hand has left the dish
            S["t_ph"] = t
        x = (t - S["t_ph"]) / 2.8
        s = smooth(x)
        th = S["th_out"] * (1 - smooth(x / 0.85))
        phi = PHI * (1 - smooth((x - 0.5) / 0.5))
        sp = smooth(x / 0.7)
        R = Ry(-math.radians(th)) @ Rz(phi) @ S["Rg"]
        pd = lerp(S["p_out"], S["lifted"], sp) + np.array([0, 0, 0.03 * math.sin(math.pi * sp)])
        q = command("pour", pd, R)
        if t - S["t_ph"] >= 3.0:
            S["phase"] = "lower"
            S["t_ph"] = t
        return {"q": q, "grip": grip_closed}
    if ph == "lower":               # put it down where it was
        tau = t - S["t_ph"]
        s = smooth(tau / 1.2)
        pd = S["lifted"] + np.array([0, 0, -0.039 * s])
        # stop lowering early if the flask is already on the bench
        fz = float(obs["objects"]["flask"]["pos"][2])
        q = command("pour", pd, S["Rg"])
        if tau >= 1.4 or (tau > 1.0 and fz < S["flask0"][2] + 0.0008):
            S["phase"] = "release"
            S["t_ph"] = t
            S["p_down"] = pd
        return {"q": q, "grip": grip_closed}
    if ph == "release":
        q = command("pour", S["p_down"], S["Rg"])
        if t - S["t_ph"] >= 0.6:
            S["phase"] = "retract"
            S["t_ph"] = t
        return {"q": q, "grip": g_open}
    if ph == "retract":
        s = smooth((t - S["t_ph"]) / 1.0)
        pd = S["p_down"] + np.array([0, -0.10 * s, 0.02 * s])
        q = command("pour", pd, S["Rg"])
        if t - S["t_ph"] >= 1.1:
            S["phase"] = "done"
        return {"q": q, "grip": g_open}
    return {"q": S["qc"]["pour"], "grip": g_open}


# ---------------------------------------------------------------- lid arm
def hand_xrange(p, R):
    """x extent of the hand box (tool frame: x +-3.25 cm, y +-10.5 cm, z -16..+1 cm)."""
    xs = []
    for cx in (-0.0325, 0.0325):
        for cy in (-0.105, 0.105):
            for cz in (-0.16, 0.01):
                xs.append(p[0] + R[0, 0] * cx + R[0, 1] * cy + R[0, 2] * cz)
    return min(xs), max(xs)


HAND_C = np.array([0.0, 0.0, -0.075])          # hand box centre in the tool frame
HAND_E = np.array([0.0325, 0.105, 0.085])       # half extents


def hand_gap(p1, R1, p2, R2, margin):
    """True if two hand boxes, each grown by `margin`, are separated (separating-axis test)."""
    c1 = p1 + R1 @ HAND_C
    c2 = p2 + R2 @ HAND_C
    e = HAND_E + margin
    d = c2 - c1
    axes = [R1[:, i] for i in range(3)] + [R2[:, i] for i in range(3)]
    for i in range(3):
        for k in range(3):
            c = np.cross(R1[:, i], R2[:, k])
            n = np.linalg.norm(c)
            if n > 1e-6:
                axes.append(c / n)
    for a in axes:
        r1 = np.sum(e * np.abs(R1.T @ a))
        r2 = np.sum(e * np.abs(R2.T @ a))
        if abs(d @ a) > r1 + r2:
            return True
    return False


def lid_step(t, obs):
    ph = S["lphase"]
    Rl = S["Rl"]
    g_closed = S["lid_contact"] - 0.004
    lid0 = S["lid0"]
    grip_pt = np.array([lid0[0], lid0[1], lid0[2] + 0.6 * S["lid_h"]])
    dt = S["dt"]
    if ph == "descend":
        s = smooth((t - 0.5) / 1.5)
        pd = lerp(S["l_start"], grip_pt, s)
        q = command("lid", pd, Rl)
        if t >= 2.2:
            S["lphase"] = "grip"
        return {"q": q, "grip": 0.04}
    if ph == "grip":
        q = command("lid", grip_pt, Rl)
        if t >= T_OPEN:
            S["lphase"] = "up"
            S["lt"] = t
        return {"q": q, "grip": g_closed}
    up = grip_pt + np.array([0, 0, LID_UP1])
    aside = grip_pt + np.array([LID_DX, LID_DY, LID_UP2])
    if ph == "up":                  # straight up: the lid rim is 2 mm from the lamp
        s = smooth((t - S["lt"]) / 0.26)
        pd = lerp(grip_pt, up, s)
        q = command("lid", pd, Rl)
        lidz = float(obs["objects"]["dish_lid"]["pos"][2])
        if t - S["lt"] >= 0.26 and lidz > lid0[2] + LID_UP1 - 0.008:
            S["lphase"] = "aside"
            S["lt"] = t
        return {"q": q, "grip": g_closed}
    if ph == "aside":               # up and back towards the flame, out of the pour's way
        x = (t - S["lt"]) / 0.38
        pd = lerp(up, aside, smooth(x))
        pd[2] = up[2] + (aside[2] - up[2]) * smooth(x / 0.6)
        q = command("lid", pd, Rl)
        if S["phase"] not in ("move_in", "ramp", "flow") and t - S["lt"] > 0.35:
            S["lphase"] = "back"
            S["lt"] = t
            S["lprog"] = 0.0
        return {"q": q, "grip": g_closed}
    # target above the seat, corrected by the measured lid offset in the hand
    base = np.asarray(obs["objects"]["dish_base"]["pos"], float)
    lidp = np.asarray(obs["objects"]["dish_lid"]["pos"], float)
    lt = np.asarray(obs["arms"]["lid"]["tool_pos"], float)
    off = lt[:2] - lidp[:2]           # tool minus lid, horizontal
    if "off" not in S:
        S["off"] = off
    S["off"] = 0.8 * S["off"] + 0.2 * off
    seat_tool = np.array([base[0] + S["off"][0], base[1] + S["off"][1],
                          grip_pt[2] + (base[2] - S["dish0"][2])])
    above = seat_tool + np.array([0, 0, LID_ABOVE])
    if ph == "back":
        # advance only while the lid hand stays clear (in x) of the retreating pour hand
        tpp = np.asarray(obs["arms"]["pour"]["tool_pos"], float)
        tpR = quat2mat(obs["arms"]["pour"]["tool_quat"])
        pour_xmin = hand_xrange(tpp, tpR)[0]
        prog = S["lprog"]
        nxt = min(1.0, prog + dt / 0.35)
        pd = lerp(aside, above, smooth(nxt))
        if hand_xrange(pd, Rl)[1] < pour_xmin - 0.025 or hand_gap(pd, Rl, tpp, tpR, 0.02) or S["phase"] in ("home", "lower", "release", "retract", "done"):
            prog = nxt
        S["lprog"] = prog
        pd = lerp(aside, above, smooth(prog))
        q = command("lid", pd, Rl)
        if prog >= 1.0 and np.linalg.norm(lidp[:2] - base[:2]) < 0.004:
            S["lphase"] = "lower"
            S["lt"] = t
        return {"q": q, "grip": g_closed}
    if ph == "lower":
        # down to just above engagement, then the last 9 mm; lid xy servoed onto the base
        tau = t - S["lt"]
        rest = seat_tool.copy()
        e = base[:2] - lidp[:2]
        S["lcorr"] = np.clip(S.get("lcorr", np.zeros(2)) + 0.12 * e, -0.006, 0.006)
        rest[:2] += S["lcorr"]
        hover = rest + np.array([0, 0, 0.009])
        abv = above.copy()
        abv[:2] = rest[:2]
        if tau < 0.22:
            pd = lerp(abv, hover, smooth(tau / 0.22))
        elif tau < 0.27:
            pd = hover
        else:
            pd = lerp(hover, rest, smooth((tau - 0.27) / 0.13))
        q = command("lid", pd, Rl)
        S["l_rest"] = rest
        if (tau > 0.38 and obs.get("lid_seated")) or tau > 0.9:
            S["lphase"] = "settle"
            S["lt"] = t
        return {"q": q, "grip": g_closed}
    if ph == "settle":
        q = command("lid", S["l_rest"], Rl)
        if t - S["lt"] >= 0.15:
            S["lphase"] = "release"
            S["lt"] = t
        return {"q": q, "grip": g_closed}
    if ph == "release":
        q = command("lid", S["l_rest"], Rl)
        if t - S["lt"] >= 0.5:
            S["lphase"] = "leave"
            S["lt"] = t
            S["l_rel"] = S["l_rest"]
        return {"q": q, "grip": 0.04}
    if ph == "leave":
        x = (t - S["lt"]) / 1.2           # straight up off the lid first, then away to +Y
        pd = S["l_rel"] + np.array([0, 0.20 * smooth((x - 0.4) / 0.6), 0.12 * smooth(x / 0.5)])
        q = command("lid", pd, Rl)
        if t - S["lt"] >= 1.3:
            S["lphase"] = "done"
        return {"q": q, "grip": 0.04}
    if S["phase"] == "done" and S.get("finished_at") is None:
        S["finished_at"] = t + 0.5
    return {"q": S["qc"]["lid"], "grip": 0.04}
