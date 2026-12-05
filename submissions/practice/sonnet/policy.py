import math
import numpy as np

S = {}
P = dict(
    stage_lip=(0.345, -0.19, 0.20), pour_lip=(0.335, 0.0, 0.11), theta_pre=1.48,
    target_ml=23.5, lid_dy=0.15, lid_lift=0.02, v_lid=0.5, v_flask=0.5,
)


def reset(info):
    S.clear()
    S["cp"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["cl"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["ph"] = 0
    S["tph"] = 0.0
    S["last_t"] = 0.0


def glide(a, b, t, sec):
    x = min(1.0, max(0.0, t / sec))
    return a + (b - a) * (3 * x * x - 2 * x * x * x)


def ry(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def quat_tilt(theta):
    a = -theta
    return qmul(np.array([math.cos(a/2), 0, math.sin(a/2), 0]), S["q0"])


def lip_of(F, up):
    u = np.array(up)
    th = math.atan2(-u[0], u[2])
    d = np.array([-math.cos(th), 0, -math.sin(th)])
    return np.array(F) + 0.18*u + 0.017*d


def step_toward(cur, goal, v, dt):
    d = goal - cur
    n = np.linalg.norm(d)
    if n <= v*dt:
        return goal.copy()
    return cur + d/n*v*dt


def setph(n, t):
    S["ph"] = n
    S["tph"] = t
    print("phase", n, round(t, 2)) if S.get("verbose") else None


def act(obs):
    t = obs["t"]
    dt = max(1e-3, t - S["last_t"]) if t > S["last_t"] else 0.02
    S["last_t"] = t
    ap = obs["arms"]["pour"]
    al = obs["arms"]["lid"]
    O = obs["objects"]
    F = np.array(O["flask"]["pos"])
    tp = np.array(ap["tool_pos"])
    tl = np.array(al["tool_pos"])
    if "init" not in S:
        S["init"] = True
        S["q0"] = np.array(ap["tool_quat"])
        S["qL"] = np.array(al["tool_quat"])
        S["tl0"] = tl.copy()
        S["tp0"] = tp.copy()
        S["F0"] = F.copy()
        lid = O["dish_lid"]["pos"]
        S["lid_hold"] = np.array([lid[0], lid[1], lid[2] + 0.6*S["skirt"]])
        S["lidz0"] = lid[2]
        S["neck"] = np.array([F[0], F[1], F[2] + 0.162])
        S["theta"] = 0.0
        S["lidcmd"] = tl.copy()
        S["lidgrip"] = 0.04
        S["pgrip"] = 0.035
        S["lipc"] = None
        S["off"] = None
        S["flow_seen"] = False
        S["tpcmd"] = tp.copy()
    ph = S["ph"]
    tt = t - S["tph"]
    lid_home = S["lid_hold"]
    lid_gripc = S["cl"] - 0.004
    pour_gripc = S["cp"] - 0.004
    stage = np.array(P["stage_lip"])
    pourlip = np.array(P["pour_lip"])
    # nominal dish centre based pour location
    dish = np.array(O["dish_base"]["pos"])
    pourlip = np.array([dish[0] + (pourlip[0]-0.34), dish[1], pourlip[2]])
    stage = np.array([dish[0] + (stage[0]-0.34), dish[1] + stage[1], stage[2]])

    # ---- lid arm commands
    lidpos = S["lidcmd"]
    lidgrip = S["lidgrip"]
    pourpos = S["tpcmd"]
    quat_p = quat_tilt(S["theta"])

    def pour_goto(lipgoal, thgoal, v=None, vth=1.0):
        v = v or P["v_flask"]
        S["theta"] = S["theta"] + max(-vth*dt, min(vth*dt, thgoal - S["theta"]))
        S["lipc"] = step_toward(S["lipc"], lipgoal, v, dt)
        return S["lipc"] - ry(S["theta"]) @ S["off"]

    if ph == 0:
        # lid arm descends and grips; pour arm goes to the neck and grips
        lidpos = glide(S["tl0"], lid_home, t, 1.2)
        lidgrip = 0.04 if t < 1.5 else lid_gripc
        n = S["neck"]
        start = S["tp0"]
        pourpos = glide(start, n, t, 1.6)
        S["pgrip"] = 0.035 if t < 1.8 else pour_gripc
        S["lidcmd"] = lidpos
        if t > 2.8:
            S["off"] = lip_of(F, O["flask"]["up"]) - tp
            S["lipc"] = lip_of(F, O["flask"]["up"])
            S["liftstart"] = S["lipc"].copy()
            setph(1, t)
    elif ph == 1:
        # lift and stage the flask
        lg = np.array([stage[0], stage[1], stage[2]])
        if S["lipc"][2] < 0.235 and not S.get("raised"):
            pourpos = pour_goto(np.array([S["lipc"][0], S["lipc"][1], 0.24]), 0.0, vth=0.8, v=0.15)
        else:
            S["raised"] = True
            pourpos = pour_goto(lg, P["theta_pre"], vth=0.8)
        S["pgrip"] = pour_gripc
        lidgrip = lid_gripc
        if np.linalg.norm(S["lipc"] - lg) < 1e-3 and abs(S["theta"]-P["theta_pre"]) < 1e-3 and tt > 0.5:
            setph(2, t)
    elif ph == 2:
        # lid lifts and moves aside
        lidgrip = lid_gripc
        up = lid_home + [0, 0, P["lid_lift"]]
        side = up + [0, P["lid_dy"], 0]
        if tt < 0.4:
            lidpos = glide(lid_home, up, tt, 0.4)
        else:
            lidpos = step_toward(S["lidcmd"], side, P["v_lid"], dt)
        S["lidcmd"] = lidpos
        pourpos = S["tpcmd"]
        if lidpos[1] - lid_home[1] > 0.05 and tt > 0.5:
            setph(3, t)
    elif ph == 3:
        lidgrip = lid_gripc
        side = lid_home + [0, P["lid_dy"], P["lid_lift"]]
        lidpos = step_toward(S["lidcmd"], side, P["v_lid"], dt)
        S["lidcmd"] = lidpos
        fl = obs["liquid"]["flow_ml_s"]
        dml = obs["liquid"]["dish_ml"]
        if fl > 0.05:
            S["flow_seen"] = True
        # tilt control
        lipy = S["lipc"][1] - dish[1]
        if lipy < -0.03:
            thg = P["theta_pre"]
            vth = 1.0
        elif not S["flow_seen"]:
            thg = S["theta"] + 0.5
            vth = 0.8
        else:
            rate = max(-0.5, min(0.5, 0.06*(10.0 - fl)))
            thg = S["theta"] + rate
            vth = 0.5
        thg = min(thg, 1.85)
        pourpos = pour_goto(pourlip, thg, vth=vth)
        S["max_flow"] = max(S.get("max_flow", 0), fl)
        if dml + 0.25*fl >= P["target_ml"]:
            setph(4, t)
    elif ph == 4:
        lidgrip = lid_gripc
        side = lid_home + [0, P["lid_dy"], P["lid_lift"]]
        lidpos = step_toward(S["lidcmd"], side, P["v_lid"], dt)
        S["lidcmd"] = lidpos
        lg = stage
        pourpos = pour_goto(lg, P["theta_pre"] - 0.5, vth=2.0, v=0.6)
        lipy = S["lipc"][1] - dish[1]
        if lipy < -0.14 and S["theta"] < P["theta_pre"] + 0.2:
            setph(5, t)
    elif ph == 5:
        # lid returns
        up = lid_home + [0, 0, P["lid_lift"]]
        side = up + [0, P["lid_dy"], 0]
        lg = stage
        pourpos = pour_goto(lg, 0.3, vth=1.0, v=0.4)
        lidgrip = lid_gripc
        lobj = np.array(O["dish_lid"]["pos"])
        delta = tl - lobj
        seat = np.array([dish[0], dish[1], S["lidz0"]])
        above = seat + [0.004, 0, P["lid_lift"] + 0.004]
        err = np.linalg.norm((lobj - above)[:2])
        if not S.get("aligned") and (err > 0.0015 or lobj[2] < above[2] - 0.004):
            lidpos = step_toward(S["lidcmd"], above + delta, P["v_lid"], dt)
            if err < 0.0015:
                S["aligned"] = True
        else:
            S["aligned"] = True
            lidpos = step_toward(S["lidcmd"], seat + [0.001, 0, 0.0005] + delta, 0.12, dt)
            if obs["lid_seated"] and lobj[2] < S["lidz0"] + 0.0015:
                setph(6, t)
        S["lidcmd"] = lidpos
    elif ph == 6:
        # release lid, lid arm retreats up; flask returns
        lidgrip = 0.04
        if tt > 0.2:
            lidpos = step_toward(S["lidcmd"], S["tl0"], 0.3, dt)
            S["lidcmd"] = lidpos
        # flask: upright above its place
        home_lip = lip_of(S["F0"], [0, 0, 1])
        above = home_lip + [0, 0, 0.02]
        # first move there with tilt going to 0
        pourpos = pour_goto(above, 0.0, vth=0.6, v=0.3)
        if np.linalg.norm(S["lipc"] - above) < 2e-3 and abs(S["theta"]) < 1e-3:
            setph(7, t)
    elif ph == 7:
        lidgrip = 0.04
        lidpos = step_toward(S["lidcmd"], S["tl0"], 0.3, dt)
        S["lidcmd"] = lidpos
        home_lip = lip_of(S["F0"], [0, 0, 1])
        pourpos = pour_goto(home_lip + [0, 0, 0.002], 0.0, vth=0.6, v=0.05)
        if np.linalg.norm(S["lipc"] - (home_lip + [0, 0, 0.002])) < 1e-3:
            setph(8, t)
    elif ph == 8:
        lidgrip = 0.04
        lidpos = step_toward(S["lidcmd"], S["tl0"], 0.3, dt)
        S["lidcmd"] = lidpos
        S["pgrip"] = 0.035
        pourpos = S["tpcmd"]
        if tt > 0.8:
            setph(9, t)
    elif ph == 9:
        lidgrip = 0.04
        lidpos = step_toward(S["lidcmd"], S["tl0"], 0.3, dt)
        S["lidcmd"] = lidpos
        pourpos = step_toward(S["tpcmd"], S["tp0"], 0.2, dt)
        if tt > 2.5:
            return None
    S["tpcmd"] = np.array(pourpos)
    S["lidgrip"] = lidgrip
    return {"pour": {"pos": list(map(float, pourpos)), "quat": list(map(float, quat_tilt(S["theta"]))), "grip": float(S["pgrip"])},
            "lid": {"pos": list(map(float, lidpos)), "quat": list(map(float, S["qL"])), "grip": float(lidgrip)}}
