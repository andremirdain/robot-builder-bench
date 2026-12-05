import math
import numpy as np

S = {}
P = dict(
    th_pre=85.0,
    th_rate=6.0,
    flow_lo=10.0, flow_hi=16.0, lid_rise=0.012, lid_dy=0.18, lid_slide_s=0.6, go_pour_after=0.3, lid_back_s=0.5,
    th_max=140.0,
    lip_x_off=-0.015,   # pouring lip x relative to dish centre
    lip_y_off=0.0,
    lip_z=0.10,
    stand_x_off=0.09,  # standby lip x relative to dish centre
    target_ml=22.3,
    flow_lead=0.3,   # s of predicted flow added
    verbose=1,
)
REL = np.array([-0.016, 0.0, 0.018])   # tool point -> lowest rim point, flask frame


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def rotY(theta_deg):
    th = math.radians(theta_deg)
    return th


def lip_to_tool(theta_deg, lip):
    th = math.radians(theta_deg)
    r = np.array([REL[0]*math.cos(th) - REL[2]*math.sin(th), 0.0,
                  REL[0]*math.sin(th) + REL[2]*math.cos(th)])
    return np.asarray(lip) - r


def tool_to_lip(theta_deg, tool):
    return np.asarray(tool) + (np.asarray(tool) * 0 + (np.asarray(lip_to_tool(theta_deg, np.zeros(3))) * -1))


def quat_for(theta_deg):
    h = -math.radians(theta_deg) / 2
    qr = np.array([math.cos(h), 0.0, math.sin(h), 0.0])
    return qmul(qr, S["pq0"])


def ease(x):
    x = min(1.0, max(0.0, x))
    return 3*x*x - 2*x**3


class Track:
    """a vector value that glides between targets"""
    def __init__(self, v):
        self.v = np.array(v, float)
        self.a = self.v.copy(); self.b = self.v.copy(); self.t0 = 0.0; self.d = 1e-9

    def go(self, b, t, d):
        self.a = self.v.copy(); self.b = np.array(b, float); self.t0 = t; self.d = max(d, 1e-9)

    def step(self, t):
        self.v = self.a + (self.b - self.a) * ease((t - self.t0) / self.d)
        return self.v

    def done(self, t):
        return t >= self.t0 + self.d


def reset(info):
    S.clear()
    S["contact_l"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["contact_p"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["init"] = False


def init(obs):
    S["init"] = True
    S["pq0"] = np.array(obs["arms"]["pour"]["tool_quat"])
    S["lq"] = np.array(obs["arms"]["lid"]["tool_quat"])
    pt = np.array(obs["arms"]["pour"]["tool_pos"])
    S["pstart"] = pt.copy()
    S["lstart"] = np.array(obs["arms"]["lid"]["tool_pos"])
    fl = np.array(obs["objects"]["flask"]["pos"])
    S["fl0"] = fl.copy()
    S["lid0"] = np.array(obs["objects"]["dish_lid"]["pos"])
    S["dish"] = np.array(obs["objects"]["dish_base"]["pos"])
    S["grasp"] = np.array([fl[0], fl[1], fl[2] + 0.162])
    # pour arm state: theta and lip point
    S["th"] = Track([0.0])
    S["lip"] = Track(pt + (-lip_to_tool(0, np.zeros(3))))
    S["pgrip"] = 0.035
    S["lpos"] = Track(S["lstart"])
    S["lgrip"] = 0.04
    S["pph"] = 0
    S["lph"] = 0
    S["tph"] = 0.0
    lip_g = S["grasp"] - lip_to_tool(0, np.zeros(3))
    S["lip_grasp"] = lip_g
    S["lip"].go(lip_g, 0.0, 1.8)
    d = S["dish"]
    S["lid_tool_down"] = np.array([S["lid0"][0], S["lid0"][1], S["lid0"][2] + 1.0*S["skirt"]])
    S["lpos"].go(S["lid_tool_down"] + [0, 0, 0.025], 0.0, 1.1)
    S["log_t"] = -1


def act(obs):
    t = obs["t"]
    if not S["init"]:
        init(obs)
    d = np.array(obs["objects"]["dish_base"]["pos"])
    liq = obs["liquid"]
    lidobs = obs["objects"]["dish_lid"]
    tool_l = np.array(obs["arms"]["lid"]["tool_pos"])
    cl = S["contact_l"] - 0.004
    cp = 0.004

    # ---------------- pour arm ----------------
    ph = S["pph"]
    stand = np.array([d[0] + P["stand_x_off"], d[1], P["lip_z"]])
    pourlip = np.array([d[0] + P["lip_x_off"], d[1] + P["lip_y_off"], P["lip_z"]])
    flow = liq["flow_ml_s"]
    if ph == 0 and S["lip"].done(t):          # at neck: close
        S["pgrip"] = cp; S["pph"] = 1; S["tp"] = t
    elif ph == 1 and t - S["tp"] > 0.6:       # lift straight up
        S["pph"] = 2; S["tp"] = t
        S["lip"].go(S["lip"].v + [0, 0, 0.03], t, 0.5)
    elif ph == 2 and S["lip"].done(t):        # tilt to standby
        S["pph"] = 3; S["tp"] = t
        S["th"].go([P["th_pre"]], t, 2.0)
        S["lip"].go(stand, t, 2.0)
        S["auto_z"] = True
    elif ph == 3 and S["th"].done(t):
        S["pph"] = 4; S["tp"] = t           # waiting for lid
    elif ph == 4 and S.get("go_pour"):
        S["pph"] = 5; S["tp"] = t
        S["th"].go([P["th_pre"] + 3], t, 0.4)
        S["lip"].go(pourlip, t, 0.4)
        S["thc"] = P["th_pre"] + 3
    elif ph == 5:
        if S["th"].done(t):
            S["manual"] = True
            if liq["dish_ml"] + P["flow_lead"] * flow >= P["target_ml"]:
                S["pph"] = 6; S["tp"] = t; S["manual"] = False
                S["th"].v = np.array([S["thc"]]); S["th"].a = S["th"].v.copy(); S["th"].b = S["th"].v.copy()
                S["th"].go([P["th_pre"] - 3], t, 0.35)
                S["lip"].go(stand, t, 0.35)
                S["pour_end_t"] = t
            else:
                if flow < P["flow_lo"]:
                    S["thc"] = min(P["th_max"], S["thc"] + P["th_rate"] * 0.02)
                elif flow > P["flow_hi"]:
                    S["thc"] -= P["th_rate"] * 0.02
    elif ph == 6 and S["th"].done(t):         # clear of dish, go home
        S["pph"] = 7; S["tp"] = t
        S["th"].go([0.0], t, 1.2)
        S["lip"].go(S["lip_grasp"] + np.array([0, 0, 0.03]), t, 1.2)
    elif ph == 7 and S["th"].done(t):
        S["pph"] = 8; S["tp"] = t; S["auto_z"] = False
        S["lip"].go(S["lip_grasp"] + np.array([0, 0, 0.002]), t, 0.5)
    elif ph == 8 and S["lip"].done(t):
        S["pph"] = 9; S["tp"] = t
        S["pgrip"] = 0.035
    elif ph == 9 and t - S["tp"] > 0.5:
        S["pph"] = 10; S["tp"] = t
        S["lip"].go(S["lip_grasp"] + np.array([0, -0.1, 0.002]), t, 1.0)
    elif ph == 10 and S["lip"].done(t):
        S["pph"] = 11

    if S.get("manual") and S["pph"] == 5:
        th = S["thc"]
    else:
        th = S["th"].step(t)[0]
    lip = S["lip"].step(t).copy()
    if S.get("auto_z"):
        r = math.radians(min(th, 90.0))
        lip[2] = max(lip[2], 0.01 + 0.18 * math.cos(r) + 0.0525 * math.sin(r))
    ptool = lip_to_tool(th, lip)
    pquat = quat_for(th)

    # ---------------- lid arm ----------------
    lph = S["lph"]
    if lph == 0 and S["lpos"].done(t) and not S.get("hov"):
        S["hov"] = True
        S["lpos"].go(S["lid_tool_down"], t, 1.0)
    elif lph == 0 and S["lpos"].done(t):
        S["lgrip"] = cl; S["lph"] = 1; S["tl"] = t
    elif lph == 1 and t - S["tl"] > 0.6 and S["pph"] >= 4:   # lift
        S["lph"] = 2; S["tl"] = t
        S["off"] = np.array(lidobs["pos"]) - tool_l
        S["lpos"].go(S["lpos"].v + [0, 0, P["lid_rise"]], t, 0.25)
    elif lph == 2 and S["lpos"].done(t):
        S["lph"] = 3; S["tl"] = t
        S["lpos"].go(S["lpos"].v + [0, P["lid_dy"], 0.02], t, P["lid_slide_s"])
    elif lph == 3 and t - S["tl"] > P["go_pour_after"]:
        S["go_pour"] = True
        S["lph"] = 4
    elif lph == 4 and S["lpos"].done(t):
        S["lph"] = 5
    elif lph == 5 and S["pph"] >= 6 and t - S["tp"] > 0.0:     # flask leaving: come back
        S["lph"] = 6; S["tl"] = t
        tgt = np.array([d[0] - S["off"][0], d[1] - S["off"][1], S["lpos"].v[2] - 0.0])
        S["lpos"].go(tgt, t, P["lid_back_s"])
    elif lph == 6 and S["lpos"].done(t):
        S["lph"] = 7; S["tl"] = t
        v = S["lpos"].v.copy()
        v[2] = S["lid0"][2] - S["off"][2] + 0.0   # seated tool z
        S["lpos"].go(v, t, 0.4)
    elif lph == 7 and S["lpos"].done(t):
        S["lph"] = 8; S["tl"] = t; S["lgrip"] = 0.04
    elif lph == 8 and t - S["tl"] > 0.5:
        S["lph"] = 9; S["tl"] = t
        v = S["lpos"].v + [0, 0, 0.08]
        S["lpos"].go(v, t, 0.6)
    elif lph == 9 and S["lpos"].done(t):
        S["lph"] = 10
    lp = S["lpos"].step(t)

    if P["verbose"] and t - S["log_t"] >= 0.25:
        S["log_t"] = t
        print("t=%.2f pph=%d lph=%d th=%.1f flow=%.2f dish=%.2f flask=%.1f spill=%.2f" % (
            t, S["pph"], S["lph"], th, liq["flow_ml_s"], liq["dish_ml"], liq["flask_ml"], liq["spilled_ml"]))
    if S["pph"] == 11 and S["lph"] == 10:
        S["fin"] = S.get("fin", t)
        if t - S["fin"] > 0.5:
            return None
    return {"pour": {"pos": ptool, "quat": pquat, "grip": S["pgrip"]},
            "lid": {"pos": lp, "quat": S["lq"], "grip": S["lgrip"]}}
