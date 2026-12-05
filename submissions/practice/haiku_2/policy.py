import math
import numpy as np

DT = 0.02
S = {}

FLASK_H = 0.18          # flask height, underside centre to mouth
DISH_ML = 22.5          # stop pouring here (target 20 mL, need >= 21 for full floor)
MOUTH_Z = 0.10          # mouth height while pouring
PHI = math.radians(-130.0)  # tilt about world X: flask mouth turns to +Y and down
TILT_T = 0.9
LID_LIFT_Z = 0.03       # lid underside height while carried aside
LID_ASIDE_Y = 0.16
FLASK_CLEAR_X = 0.45
SPEED = 1.0


def qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qaxis(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(ang / 2)
    return np.array([math.cos(ang / 2), axis[0]*s, axis[1]*s, axis[2]*s])


def qangle(a, b):
    d = min(1.0, abs(float(np.dot(a, b))))
    return 2.0 * math.acos(d)


def qslerp(a, b, t):
    d = float(np.dot(a, b))
    if d < 0:
        b = -b
        d = -d
    if d > 0.9995:
        return qnorm(a + t * (b - a))
    th = math.acos(d)
    s = math.sin(th)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / s


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def now():
    return float(S['obs']['t'])


def T_set(arm, pos=None, quat=None, grip=None, v=None, w=None):
    T = S['tgt'][arm]
    if pos is not None:
        T['pos'] = np.asarray(pos, float)
    if quat is not None:
        T['quat'] = qnorm(quat)
    if grip is not None:
        T['grip'] = float(grip)
    if v is not None:
        T['v'] = v
    if w is not None:
        T['w'] = w


def at(arm, tol=0.004, tolq=0.03):
    o = S['obs']['arms'][arm]
    T = S['tgt'][arm]
    C = S['cmd'][arm]
    e = np.linalg.norm(np.asarray(o['tool_pos'], float) - T['pos'])
    eq = qangle(qnorm(o['tool_quat']), T['quat'])
    return e < tol and eq < tolq and np.linalg.norm(C['pos'] - T['pos']) < 1e-4


def goto(arm, pos, quat=None, grip=None, v=0.25, w=1.5, timeout=6.0, tol=0.004):
    T_set(arm, pos=pos, quat=quat, grip=grip, v=v, w=w)
    t0 = now()
    while not at(arm, tol):
        if now() - t0 > timeout:
            print("timeout", arm, round(now(), 2))
            return False
        yield
        T_set(arm, pos=pos, quat=quat, grip=grip, v=v, w=w)
    return True


def wait(sec):
    t0 = now()
    while now() - t0 < sec:
        yield


def pour_aim(phi, mouth):
    """Hold the flask so that its mouth sits at `mouth`, tilted by phi about world X."""
    o = S['obs']
    fl = o['objects']['flask']
    up = np.asarray(fl['up'], float)
    fp = np.asarray(fl['pos'], float)
    mouth_now = fp + FLASK_H * up
    tool_now = np.asarray(o['arms']['pour']['tool_pos'], float)
    q = qmul(qaxis((1, 0, 0), phi), S['q_pour0'])
    T_set('pour', pos=tool_now + (np.asarray(mouth, float) - mouth_now), quat=q)


def zmouth(phi):
    # keep the flask base clear of the dish while it is upright; lower the mouth as it turns over
    return MOUTH_Z


def pour_script():
    F = S['F']
    fp = S['flask0']
    q0 = S['q_pour0']
    zn = float(S['obs']['arms']['pour']['tool_pos'][2])
    cl = S['contact']['pour'] - 0.002
    d = S['dish0']
    pinch = [fp[0], fp[1], zn]
    yield from goto('pour', pinch, q0, 0.035, v=0.3)
    T_set('pour', grip=cl)
    yield from wait(0.6)
    print("pour: grasped at t", round(now(), 2))
    yield from goto('pour', [fp[0], fp[1], zn + 0.06], q0, cl, v=0.2)
    yield from goto('pour', [d[0] - 0.005, d[1], zn + 0.06], q0, cl, v=0.35)
    F['pour_over'] = True
    print("pour: over dish at t", round(now(), 2))
    while not F.get('lid_aside'):
        yield
    mouth = [d[0] - 0.005, d[1] + 0.01, MOUTH_Z]
    t0 = now()
    while now() - t0 < TILT_T:
        ph = PHI * smooth((now() - t0) / TILT_T)
        pour_aim(ph, [mouth[0], mouth[1], zmouth(ph)])
        yield
    t1 = now()
    while S['obs']['liquid']['dish_ml'] < DISH_ML and now() - t1 < 8.0:
        pour_aim(PHI, [mouth[0], mouth[1], zmouth(PHI)])
        yield
    print("pour: stop at t", round(now(), 2), "dish_ml", round(S['obs']['liquid']['dish_ml'], 2))
    F['poured'] = True
    clear = [fp[0], fp[1], zn + 0.06 + 0.018]
    t2 = now()
    while now() - t2 < 0.6:
        f = smooth((now() - t2) / 0.6)
        m = np.array(mouth) * (1 - f) + np.array(clear) * f
        pour_aim(PHI * (1 - f), m)
        yield
    while S['obs']['objects']['flask']['pos'][0] < FLASK_CLEAR_X:
        pour_aim(0.0, clear)
        yield
        if now() - t2 > 12.0:
            break
    F['flask_clear'] = True
    print("pour: flask clear at t", round(now(), 2))
    while not F.get('lid_done'):
        pour_aim(0.0, clear)
        yield
    yield from goto('pour', [fp[0], fp[1], zn + 0.06], q0, cl, v=0.25)
    yield from goto('pour', pinch, q0, cl, v=0.12)
    yield from goto('pour', pinch, q0, 0.035, v=0.2)
    yield from wait(0.3)
    yield from goto('pour', [fp[0], fp[1], zn + 0.1], q0, 0.035, v=0.25)
    print("pour: released at t", round(now(), 2))


def lid_script():
    F = S['F']
    lid = S['lid0']
    ql = S['q_lid0']
    grab_z = lid[2] + 0.6 * S['skirt']
    yield from goto('lid', [lid[0], lid[1], grab_z + 0.06], ql, 0.04, v=0.3)
    yield from goto('lid', [lid[0], lid[1], grab_z], ql, 0.04, v=0.2)
    T_set('lid', grip=S['contact']['lid'] - 0.004)
    yield from wait(0.5)
    o = S['obs']
    toff = np.asarray(o['arms']['lid']['tool_pos'], float) - np.asarray(o['objects']['dish_lid']['pos'], float)
    S['toff'] = toff
    F['lid_grab'] = True
    print("lid: grabbed at t", round(now(), 2), "toff", np.round(toff, 4))
    while not F.get('pour_over'):
        yield
    d = S['dish0']
    yield from goto('lid', np.array([lid[0], lid[1], LID_LIFT_Z]) + toff, ql, None, v=0.25)
    yield from goto('lid', np.array([d[0], LID_ASIDE_Y, LID_LIFT_Z]) + toff, ql, None, v=0.3)
    F['lid_aside'] = True
    print("lid: aside at t", round(now(), 2))
    while not F.get('flask_clear'):
        yield
    F['lid_aside_ok'] = True
    dn = np.asarray(S['obs']['objects']['dish_base']['pos'], float)
    seat = S['lid0'] + (dn - S['dish0'])
    above = seat + toff + np.array([0, 0, 0.03])
    yield from goto('lid', above, ql, None, v=0.35)
    t0 = now()
    while not S['obs']['lid_seated'] and now() - t0 < 8.0:
        o = S['obs']
        dn = np.asarray(o['objects']['dish_base']['pos'], float)
        seat = S['lid0'] + (dn - S['dish0'])
        lp = np.asarray(o['objects']['dish_lid']['pos'], float)
        tool = np.asarray(o['arms']['lid']['tool_pos'], float)
        exy = seat[:2] - lp[:2]
        hold_z = seat[2] + toff[2] + 0.004
        if np.linalg.norm(exy) > 0.002:
            zg = max(tool[2], hold_z)
        else:
            zg = seat[2] + toff[2] - 0.001
        T_set('lid', pos=[tool[0] + exy[0], tool[1] + exy[1], zg], v=0.05)
        yield
    print("lid: seated=", S['obs']['lid_seated'], "at t", round(now(), 2))
    T_set('lid', grip=0.04)
    yield from wait(0.4)
    S['F']['lid_done'] = True
    yield from goto('lid', [above[0], above[1], above[2] + 0.06], ql, 0.04, v=0.2)
    print("lid: released at t", round(now(), 2))


def _init(obs):
    S['F'] = {}
    S['tgt'] = {}
    S['cmd'] = {}
    for arm, g in (('pour', 0.035), ('lid', 0.04)):
        a = obs['arms'][arm]
        p = np.asarray(a['tool_pos'], float)
        q = qnorm(a['tool_quat'])
        S['tgt'][arm] = {'pos': p.copy(), 'quat': q.copy(), 'grip': g, 'v': 0.25, 'w': 1.5}
        S['cmd'][arm] = {'pos': p.copy(), 'quat': q.copy(), 'grip': g}
    S['dish0'] = np.asarray(obs['objects']['dish_base']['pos'], float)
    S['lid0'] = np.asarray(obs['objects']['dish_lid']['pos'], float)
    S['flask0'] = np.asarray(obs['objects']['flask']['pos'], float)
    S['q_pour0'] = qnorm(obs['arms']['pour']['tool_quat'])
    S['q_lid0'] = qnorm(obs['arms']['lid']['tool_quat'])
    S['gens'] = {'pour': pour_script(), 'lid': lid_script()}
    S['gdone'] = {'pour': False, 'lid': False}


def _step_cmd(arm):
    C = S['cmd'][arm]
    T = S['tgt'][arm]
    d = T['pos'] - C['pos']
    n = float(np.linalg.norm(d))
    lim = T['v'] * DT * SPEED
    if n > lim:
        C['pos'] = C['pos'] + d / n * lim
    else:
        C['pos'] = T['pos'].copy()
    a = qangle(C['quat'], T['quat'])
    wl = T['w'] * DT
    if a > wl and a > 1e-9:
        C['quat'] = qslerp(C['quat'], T['quat'], wl / a)
    else:
        C['quat'] = T['quat'].copy()
    dg = T['grip'] - C['grip']
    gl = 0.2 * DT
    C['grip'] = C['grip'] + max(-gl, min(gl, dg))


def reset(info):
    S.clear()
    try:
        print("INFO", repr({k: info[k] for k in ('arms', 'labware', 'numbers', 'nominal') if k in info})[:6000])
    except Exception as ex:
        print("info dump failed", ex)
    S['contact'] = {'pour': float(info['arms']['pour']['grip_at_contact_m']),
                    'lid': float(info['arms']['lid']['grip_at_contact_m'])}
    S['skirt'] = float(info['labware']['dish']['lid_height_m'])


def act(obs):
    S['obs'] = obs
    if 'cmd' in S and abs(obs['t'] * 2 - round(obs['t'] * 2)) < 0.011:
        for arm in ('pour', 'lid'):
            a = obs['arms'][arm]
            ep = float(np.linalg.norm(np.asarray(a['tool_pos']) - S['cmd'][arm]['pos']))
            eq = qangle(qnorm(a['tool_quat']), S['cmd'][arm]['quat'])
            print("DBG", round(obs['t'], 1), arm, "pos_err", round(ep, 4), "quat_err_deg", round(math.degrees(eq), 1))
    if 'gens' not in S:
        _init(obs)
    for arm in ('pour', 'lid'):
        if not S['gdone'][arm]:
            try:
                next(S['gens'][arm])
            except StopIteration:
                S['gdone'][arm] = True
    if all(S['gdone'].values()):
        return None
    for arm in ('pour', 'lid'):
        _step_cmd(arm)
    out = {}
    for arm in ('pour', 'lid'):
        C = S['cmd'][arm]
        out[arm] = {"pos": [float(x) for x in C['pos']],
                    "quat": [float(x) for x in C['quat']],
                    "grip": float(C['grip'])}
    return out
