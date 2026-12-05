"""Pour one agar plate with two Panda arms.

Plan (all joint commands come from our own Panda kinematics + damped least squares IK):
  1. pour arm grips the flask neck, lifts it, tilts it to a safe pre-tilt and parks it at a standby
     place just beyond (+X) the lid hand, lip 6.7 cm short of its pouring spot.
     lid arm grips the lid.
  2. open phase (< 5 s): lid up 2 cm and sideways to +Y; flask slides in so its lip is over the
     dish, 8.5 cm from the flame; tilt until agar flows; regulate flow; stop at ~22.5 mL; untilt,
     slide back; lid returns and is seated.
  3. lid hand lets go and rises; flask goes back upright to its place and is released.
"""

import math
import numpy as np

# ----------------------------------------------------------------------------- kinematics
_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]
_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
_AL = [0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2]
_TOOL = {"pour": 0.107 + 0.1334, "lid": 0.107 + 0.1304}


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _tr(x, y, z):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def fk(arm, q, frames=False):
    """Tool transform (4x4) of an arm; with frames=True also joint axes/origins and link points."""
    T = S["base"][arm].copy()
    zs, ps, pts = [], [], [T[:3, 3].copy()]
    for i in range(7):
        T = T @ _rx(_AL[i]) @ _tr(_A[i], 0, 0)
        zs.append(T[:3, 2].copy())
        ps.append(T[:3, 3].copy())
        T = T @ _rz(q[i]) @ _tr(0, 0, _D[i])
        pts.append(T[:3, 3].copy())
    T = T @ _tr(0, 0, _TOOL[arm]) @ _rz(-math.pi / 4)
    if frames:
        return T, zs, ps, pts
    return T


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def Ry(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_err(R, Rd):
    return 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) + np.cross(R[:, 2], Rd[:, 2]))


def ik(arm, q_seed, pos, Rd, iters=12):
    q = np.array(q_seed, dtype=float)
    lo, hi = S["lim"][arm]
    for _ in range(iters):
        T, zs, ps, _ = fk(arm, q, frames=True)
        p = T[:3, 3]
        ep = np.asarray(pos) - p
        er = rot_err(T[:3, :3], Rd)
        if np.linalg.norm(ep) < 2e-5 and np.linalg.norm(er) < 2e-4:
            break
        J = np.zeros((6, 7))
        for i in range(7):
            J[:3, i] = np.cross(zs[i], p - ps[i])
            J[3:, i] = zs[i]
        e = np.concatenate([ep, er])
        lam = 0.02
        dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
        n = np.max(np.abs(dq))
        if n > 0.2:
            dq *= 0.2 / n
        q = np.clip(q + dq, lo, hi)
    return q


# ----------------------------------------------------------------------------- helpers
S = {}

R_LIP = 0.0152          # lip: lowest point of the rim, inner radius of the neck
H_MOUTH = 0.18
LIP_FLAME = 0.085       # horizontal lip-to-flame distance while pouring (limit 0.10)
LIP_Z = 0.115           # lip height while pouring
STANDBY_DX = 0.067      # standby lip is this much further +X
TH_STANDBY = 83.0       # deg, pre-tilt (model onset ~88.5 deg)
TARGET_ML = 23.0        # agar to let out of the flask
F_TARGET = 25.0        # mL/s wanted while pouring
LID_PARK_DY = 0.155
LID_PARK_Z = 0.05


def sstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def lerp(a, b, s):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s


def onset_model(v_ml):
    # frustum flask model: 149 mL -> 88.75, 153.7 -> 88.5, 158 -> 88.25 deg
    return 88.5 - (v_ml - 153.7) * 0.058


def reset(info):
    S.clear()
    S["dt"] = info["control_dt_s"]
    S["base"], S["lim"], S["vmax"] = {}, {}, {}
    for arm in ("pour", "lid"):
        a = info["arms"][arm]
        bx, by = a["base_xy"]
        S["base"][arm] = _tr(bx, by, 0.0) @ _rz(math.radians(a["base_yaw_deg"]))
        lim = np.array(a["joint_limits_rad"], dtype=float).reshape(7, 2)
        S["lim"][arm] = (lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        S["vmax"][arm] = np.array(a["joint_speed_limit_rad_s"], dtype=float)
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["max_open"] = info["numbers"]["max_open_s"]


def move_q(arm, pos, R):
    """IK from the last command, rate limited; returns joint command."""
    qc = S["qcmd"][arm]
    qn = ik(arm, qc, pos, R)
    step = 0.8 * S["vmax"][arm] * S["dt"]
    dq = np.clip(qn - qc, -step, step)
    S["qcmd"][arm] = qc + dq
    return S["qcmd"][arm]


def lip_meas(obs):
    f = obs["objects"]["flask"]
    return np.asarray(f["pos"]) + q2R(f["quat"]) @ S["lip_local"]


def pour_tool_pose(lip, th_deg):
    """Tool pose that puts the lip at `lip` with the flask tilted th_deg toward -X."""
    R = Ry(-math.radians(th_deg)) @ S["R0p"]
    return lip - R @ S["v_lip"], R


# ----------------------------------------------------------------------------- policy
def init(obs):
    S["qcmd"] = {a: np.array(obs["arms"][a]["q"], dtype=float) for a in ("pour", "lid")}
    S["R0p"] = q2R(obs["arms"]["pour"]["tool_quat"])
    S["R0l"] = q2R(obs["arms"]["lid"]["tool_quat"])
    S["p0p"] = np.array(obs["arms"]["pour"]["tool_pos"], dtype=float)
    S["p0l"] = np.array(obs["arms"]["lid"]["tool_pos"], dtype=float)
    o = obs["objects"]
    S["flask0"] = np.array(o["flask"]["pos"], dtype=float)
    S["base0"] = np.array(o["dish_base"]["pos"], dtype=float)
    S["lid0"] = np.array(o["dish_lid"]["pos"], dtype=float)
    S["seat_off"] = S["lid0"] - S["base0"]
    S["flame"] = np.array(o["flame"], dtype=float)
    Rf0 = q2R(o["flask"]["quat"])
    S["lip_local"] = Rf0.T @ np.array([-R_LIP, 0.0, H_MOUTH])
    S["grasp_p"] = np.array([S["flask0"][0], S["flask0"][1], S["p0p"][2]])
    S["lift_p"] = S["grasp_p"] + np.array([0.0, 0.0, 0.04])
    S["lid_grasp"] = S["lid0"] + np.array([0.0, 0.0, 0.8 * S["skirt"]])
    S["v_lip"] = S["R0p"].T @ (S["flask0"] + np.array([-R_LIP, 0, H_MOUTH]) - S["grasp_p"])
    dish = S["base0"]
    S["L_pour"] = np.array([S["flame"][0] + LIP_FLAME, dish[1], LIP_Z])
    # keep the lip exactly LIP_FLAME from the flame horizontally
    dy = S["L_pour"][1] - S["flame"][1]
    S["L_pour"][0] = S["flame"][0] + math.sqrt(max(LIP_FLAME ** 2 - dy * dy, 0.0))
    S["L_stby"] = S["L_pour"] + np.array([STANDBY_DX, 0.0, 0.0])
    S["corr"] = np.zeros(3)
    S["ph_p"], S["tp"] = "approach", 0.0
    S["ph_l"], S["tl"] = "wait", 0.0
    S["pour_grip"] = 0.035
    S["lid_grip"] = 0.04
    S["th"] = 0.0
    S["T0"] = None
    S["v_lip_acc"] = []
    S["lid_off_acc"] = []
    S["done"] = False


def set_p(ph, t):
    S["ph_p"], S["tp"] = ph, t


def set_l(ph, t):
    S["ph_l"], S["tl"] = ph, t


def act(obs):
    t = float(obs["t"])
    if "qcmd" not in S:
        init(obs)
    o = obs["objects"]
    liq = obs["liquid"]
    ap, al = obs["arms"]["pour"], obs["arms"]["lid"]
    tool_p = np.array(ap["tool_pos"], dtype=float)
    tool_l = np.array(al["tool_pos"], dtype=float)
    lid_pos = np.array(o["dish_lid"]["pos"], dtype=float)
    base_pos = np.array(o["dish_base"]["pos"], dtype=float)
    open_t = (t - S["T0"]) if S["T0"] is not None else 0.0

    # ======================================================== lid arm
    ph, tl = S["ph_l"], t - S["tl"]
    Rl = S["R0l"]
    if ph == "wait":
        pl = S["p0l"]
        if t > 0.2:
            set_l("down", t)
    elif ph == "down":
        pl = lerp(S["p0l"], S["lid_grasp"], sstep(tl / 1.5))
        if tl > 1.7:
            set_l("close", t)
    elif ph == "close":
        pl = S["lid_grasp"]
        S["lid_grip"] = S["lid_contact"] - 0.004
        if tl > 0.6:
            set_l("hold", t)
    elif ph == "hold":
        pl = S["lid_grasp"]
        if S["ph_p"] == "standby" and t - S["tp"] > 1.5 and abs(liq["flow_ml_s"]) < 1e-6:
            S["T0"] = t
            S["flask_ml0"] = liq["flask_ml"]
            set_l("lift", t)
    elif ph == "lift":
        S["lift_l"] = S["lid_grasp"] + np.array([0, 0, 0.02])
        pl = lerp(S["lid_grasp"], S["lift_l"], sstep(tl / 0.15))
        if tl >= 0.15:
            S["park"] = np.array([S["lid_grasp"][0], base_pos[1] + LID_PARK_DY, LID_PARK_Z])
            set_l("side", t)
    elif ph == "side":
        s = sstep(tl / 0.4)
        pl = lerp(S["lift_l"], S["park"], s)
        if tl >= 0.4:
            set_l("park", t)
    elif ph == "park":
        pl = S["park"]
        S["lid_off_acc"].append(lid_pos - tool_l)
        if S.get("lid_go"):
            off = np.mean(S["lid_off_acc"][-10:], axis=0)
            S["lid_off"] = off
            seat_lid = base_pos + S["seat_off"]
            S["seat_tool"] = seat_lid - off
            S["seat_tool"][2] = max(S["seat_tool"][2], S["lid_grasp"][2] - 0.0015)
            S["hover"] = S["seat_tool"] + np.array([0, 0, 0.014])
            S["corr_l"] = np.zeros(3)
            set_l("back", t)
    elif ph == "back":
        s = sstep(tl / 0.38)
        pl = lerp(S["park"], S["hover"], s)
        if tl >= 0.44:
            set_l("hover", t)
    elif ph == "hover":
        err = (base_pos + S["seat_off"]) - lid_pos
        err[2] = 0.0
        S["corr_l"] = np.clip(S["corr_l"] + 6.0 * err * S["dt"], -0.005, 0.005)
        pl = S["hover"] + S["corr_l"]
        if (tl >= 0.06 and np.linalg.norm(err) < 0.0006) or tl >= 0.2:
            set_l("descend", t)
    elif ph == "descend":
        err = (base_pos + S["seat_off"]) - lid_pos
        err[2] = 0.0
        S["corr_l"] = np.clip(S["corr_l"] + 3.0 * err * S["dt"], -0.005, 0.005)
        s = sstep(tl / 0.22)
        pl = lerp(S["hover"], S["seat_tool"], s) + S["corr_l"]
        if tl >= 0.28 and (obs["lid_seated"] or tl > 0.8):
            S["pl_rel"] = pl
            set_l("release", t)
    elif ph == "release":
        pl = S["pl_rel"]
        S["lid_grip"] = 0.04
        if tl > 0.3:
            set_l("up", t)
    elif ph == "up":
        top = S["pl_rel"] + np.array([0, 0.0, 0.12])
        pl = lerp(S["pl_rel"], top, sstep(tl / 1.0))
        if tl > 1.1:
            set_l("end", t)
    else:  # end
        pl = S["pl_rel"] + np.array([0, 0.0, 0.12])

    ql = move_q("lid", pl, Rl)

    # ======================================================== pour arm
    ph, tp = S["ph_p"], t - S["tp"]
    lip_now = lip_meas(obs)
    integrate = False
    if ph == "approach":
        pp, Rp = lerp(S["p0p"], S["grasp_p"], sstep(tp / 1.2)), S["R0p"]
        if tp > 1.4:
            set_p("close", t)
    elif ph == "close":
        pp, Rp = S["grasp_p"], S["R0p"]
        S["pour_grip"] = max(0.0, S["pour_contact"] - 0.006)
        if tp > 0.6:
            set_p("lift", t)
    elif ph == "lift":
        pp, Rp = lerp(S["grasp_p"], S["lift_p"], sstep(tp / 1.0)), S["R0p"]
        if tp > 1.0:
            S["v_lip_acc"].append(S["R0p"].T @ (lip_now - tool_p))
        if tp > 1.5:
            v = np.mean(S["v_lip_acc"], axis=0)
            if np.linalg.norm(v - S["v_lip"]) < 0.02:
                S["v_lip"] = v
            S["stby_start"], _ = pour_tool_pose(S["L_stby"], TH_STANDBY)
            set_p("to_standby", t)
    elif ph == "to_standby":
        s = min(1.0, tp / 3.2)
        th = TH_STANDBY * sstep(s / 0.6)
        S["th"] = th
        g_end, _ = pour_tool_pose(S["L_stby"], TH_STANDBY)
        sxy = sstep((s - 0.4) / 0.6)
        pp = lerp(S["lift_p"], g_end, sxy)
        sz = sstep((s - 0.55) / 0.45)
        pp[2] = S["lift_p"][2] + (g_end[2] - S["lift_p"][2]) * sz
        Rp = Ry(-math.radians(th)) @ S["R0p"]
        if tp > 3.4:
            set_p("standby", t)
    elif ph == "standby":
        S["th"] = TH_STANDBY
        pp, Rp = pour_tool_pose(S["L_stby"] + S["corr"], TH_STANDBY)
        integrate = True
        if S["ph_l"] in ("side", "park") and tool_l[1] - base_pos[1] > 0.09:
            S["corr_tr"] = S["corr"].copy()
            set_p("slide_in", t)
    elif ph == "slide_in":
        s = sstep(tp / 0.42)
        S["th"] = TH_STANDBY + 3.0 * sstep(tp / 0.25)
        L = lerp(S["L_stby"], S["L_pour"], s) + S["corr"]
        pp, Rp = pour_tool_pose(L, S["th"])
        if tp >= 0.46:
            S["thA"] = onset_model(S["flask_ml0"]) - 1.0
            set_p("tiltA", t)
    elif ph in ("tiltA", "search", "pour"):
        poured = S["flask_ml0"] - liq["flask_ml"]
        flow = liq["flow_ml_s"]
        flowing = flow > 0.3 or poured > 0.3
        dt = S["dt"]
        if ph == "tiltA":
            S["th"] = min(S["thA"], S["th"] + 15.0 * dt)
            if flowing:
                set_p("pour", t)
            elif S["th"] >= S["thA"]:
                set_p("search", t)
        elif ph == "search":
            S["th"] += 6.0 * dt
            if flowing:
                set_p("pour", t)
            elif S["th"] > onset_model(S["flask_ml0"]) + 9.0:
                S["th_stop"] = S["th"]
                set_p("back", t)
        else:
            w = float(np.clip(0.25 * (F_TARGET - flow), -3.0, 5.0))
            S["th"] += w * dt
            if poured + max(flow, 0.0) * 0.10 >= TARGET_ML:
                S["th_stop"] = S["th"]
                set_p("back", t)
        if ph != "back" and open_t > S["max_open"] - 1.7 and S["ph_p"] != "back":
            S["th_stop"] = S["th"]
            set_p("back", t)
        integrate = True
        pp, Rp = pour_tool_pose(S["L_pour"] + S["corr"], S["th"])
    elif ph == "back":
        S["th"] = max(S["th_stop"] - 15.0, S["th"] - 90.0 * S["dt"])
        integrate = True
        pp, Rp = pour_tool_pose(S["L_pour"] + S["corr"], S["th"])
        if tp > 0.10 and (liq["flow_ml_s"] < 0.02 or tp > 0.8):
            S["th_ret"] = S["th"]
            set_p("slide_out", t)
    elif ph == "slide_out":
        s = sstep(tp / 0.35)
        th = S["th_ret"] + (78.0 - S["th_ret"]) * s
        S["th"] = th
        L = lerp(S["L_pour"], S["L_stby"], s) + S["corr"]
        pp, Rp = pour_tool_pose(L, th)
        if lip_now[0] - S["L_pour"][0] > 0.022 or tp > 0.3:
            S["lid_go"] = True
        if tp > 0.4:
            set_p("standby2", t)
    elif ph == "standby2":
        S["th"] = 78.0
        pp, Rp = pour_tool_pose(S["L_stby"] + S["corr"], 78.0)
        if S["ph_l"] == "end" or (S["ph_l"] == "up" and t - S["tl"] > 0.6):
            S["ret_start"] = pp.copy()
            set_p("return", t)
    elif ph == "return":
        s = min(1.0, tp / 3.2)
        th = 78.0 * (1.0 - sstep((s - 0.4) / 0.6))
        sxy = sstep(s / 0.6)
        pp = lerp(S["ret_start"], S["lift_p"], sxy)
        sz = sstep(s / 0.45)
        pp[2] = S["ret_start"][2] + (S["lift_p"][2] - S["ret_start"][2]) * sz
        Rp = Ry(-math.radians(th)) @ S["R0p"]
        if tp > 3.5:
            set_p("lower", t)
    elif ph == "lower":
        if "place_p" not in S:
            h = tool_p[2] - float(o["flask"]["pos"][2])
            S["place_p"] = np.array([S["grasp_p"][0], S["grasp_p"][1], S["flask0"][2] + h + 0.002])
        pp, Rp = lerp(S["lift_p"], S["place_p"], sstep(tp / 1.2)), S["R0p"]
        if tp > 1.4:
            set_p("open", t)
    elif ph == "open":
        pp, Rp = S["place_p"], S["R0p"]
        S["pour_grip"] = 0.035
        if tp > 0.5:
            S["away_from"] = pp.copy()
            set_p("away", t)
    elif ph == "away":
        tgt = S["away_from"] + np.array([0, -0.10, 0.0])
        pp, Rp = lerp(S["away_from"], tgt, sstep(tp / 1.0)), S["R0p"]
        if tp > 1.3:
            set_p("fin", t)
    else:
        pp, Rp = S["away_from"] + np.array([0, -0.10, 0.0]), S["R0p"]
        if S["ph_l"] == "end":
            S["done"] = True

    if integrate:
        # slow integral on the lip position error (gravity sag, grasp offset)
        e = None
        if S["ph_p"] in ("standby",):
            e = S["L_stby"] - lip_now
        elif S["ph_p"] in ("tiltA", "search", "pour", "back"):
            e = S["L_pour"] - lip_now
        if e is not None:
            S["corr"] = np.clip(S["corr"] + 1.0 * e * S["dt"], -0.015, 0.015)

    qp = move_q("pour", pp, Rp)

    if S["done"]:
        return None
    return {"pour": {"q": [float(x) for x in qp], "grip": float(S["pour_grip"])},
            "lid": {"q": [float(x) for x in ql], "grip": float(S["lid_grip"])}}
