"""Pour one agar plate with two Panda arms (first-try track).

Plan
----
pour arm : grasp the flask by its neck, lift, carry it over the (still closed) dish while
           tilting to 50 deg, then creep the tilt up slowly until the first drops leave the
           flask (this finds the pouring tilt of this flask with this amount of agar; the
           drops fall next to the flame and cost a fraction of a millilitre), back off,
           retreat ~8 cm, wait for the lid to be taken off, come back in, pour under
           closed-loop control of the flow, tilt back, retreat, put the flask back.
lid arm  : park out of the way, come back once the flask has retreated, grasp the lid, lift
           it 2 cm and carry it 14.5 cm towards its own base (along the finger axis), hold
           it there face down, bring it back as soon as the stream has stopped, centre it on
           the dish from the observed offset, lower, let go, retreat.

Everything that matters is closed on the observation: flask tilt (from `up`), lip position,
flow and volume that left the flask, the lid's place in the hand and over the dish, the two
hands' positions (as the boxes of the brief) for the interlocks, the arm's lag.
"""

import math

import numpy as np

S = {}
DT = 0.02
ZAX = np.array([0.0, 0.0, 1.0])
DEG = math.pi / 180.0

# ----------------------------------------------------------------------------- numbers
TARGET_DISH_ML = 23.0        # aim; window is 15..25 with >= ~20.3 needed for coverage
MIN_OK_DISH_ML = 20.6        # below this the plate may fail on coverage (only used when time runs out)
MAX_OPEN_S = 5.0             # replaced by info["numbers"]["max_open_s"] in reset
Q_MAX = 17.0                 # mL/s while pouring
Q_MIN = 4.0
Q_MAX_LATE = 19.0            # when the open-time budget is running out
W_FWD_LATE = 0.45            # rad/s
T_TAPER = 0.21               # s : q* = remaining / T_TAPER near the end
KAPPA_P = 4.0                # 1/s  loop rate on the "angle type" part of the flow model
KAPPA_I = 3.0                # 1/s  loop rate on the "rate type" part
W_FWD_MAX = 0.30             # rad/s
W_BACK_MAX = 0.90            # rad/s
W_CUT = 60.0 * DEG           # rad/s : tilt-back rate when cutting the flow

LIP_Z_POUR = 0.125           # lip height above the bench while pouring
FLASK_CLEAR_Z = 0.040        # lowest point of the flask above the bench while carried
LIP_XI = 0.010               # lip offset from the dish centre, towards the flask side
LIP_ETA = 0.010              # lip offset away from the lid arm
FLAME_MAX = 0.094            # keep lip (and rim centre) within this of the flame
FLAME_GO = 0.0965            # lip must be this close to the flame before the tilt may reach the pouring tilt

LID_LIFT = 0.012             # height of the lid above its seat when it comes back over the dish
LID_LIFT_OUT = 0.020         # lift on the way out
LID_AWAY = 0.145             # sideways carry of the lid
LID_PARK = 0.160
LID_T_OUT = 0.50             # s for the sideways carry, going out (elbow of the lid arm at ~2/3 of its speed limit)
LID_T_BACK = 0.64            # s coming back (minimum jerk)
LID_BACK_DELAY = 0.14        # s after the stream has stopped before the lid starts back
LEAD = 0.07                  # s of lead put on fast lid moves (the tool trails a command by ~0.1 s)

HAND_HALF_Y = 0.105          # the hand as a box: half width along tool y
HAND_HALF_X = 0.0325         # half thickness along tool x
HAND_BACK = 0.160            # behind the tool point


# ----------------------------------------------------------------------------- maths
def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _q2R(q):
    w, x, y, z = [float(c) for c in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _R2q(R):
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
    q = np.array(q, dtype=float)
    return q / np.linalg.norm(q)


def _rot(axis, ang):
    a = _unit(np.asarray(axis, dtype=float))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _mj(x):
    """Minimum-jerk profile 0..1 (zero speed and zero acceleration at both ends)."""
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 - 15 * x + 6 * x * x)


def _dsmooth(x):
    return 6 * x * (1 - x) if 0.0 < x < 1.0 else 0.0


def _dmj(x):
    return 30 * x * x * (1 - x) * (1 - x) if 0.0 < x < 1.0 else 0.0


def _led(x, T):
    """Smooth 0..1 profile with a little lead for the arm's lag; never past the end."""
    return min(1.0, _smooth(x) + LEAD * _dsmooth(x) / T)


def _toward(cur, tgt, step):
    d = tgt - cur
    if abs(d) <= step:
        return tgt
    return cur + math.copysign(step, d)


# ----------------------------------------------------------------------------- flow model + tilt control
class TiltBrain:
    """Finds the pouring tilt, identifies how the flow answers to tilt, and doses the pour.

    Model fitted on line (all flowing samples):   tilt = th00 + a * out + b * q
        out = mL that left the flask so far, q = flow in mL/s.
        a (rad/mL)     : how much further the flask must tip per mL poured  ("rate type")
        b (rad/(mL/s)) : extra tilt needed per unit of flow                 ("angle type")
    Control (tilt rate):  w = KAPPA_P*b*(q*-q) + a*q* + wI ,  wI' = KAPPA_I*a*(q*-q)
    """

    def __init__(self, dt=DT):
        self.dt = dt
        self.th_cmd = 0.0          # commanded hand tilt (rad)
        self.v0 = None             # mL in the flask at the very start
        self.prev_ml = None
        self.q = 0.0
        self.out = 0.0
        self.active = False
        self.th_f = 0.0
        self.th_h = 0.0
        self.pts = []              # [tilt, out, q, weight]
        self.th_lo = None          # bracket of th00
        self.th_hi = None
        self.last_zero_th = None
        self.a = 0.0
        self.b = 0.0
        self.th00 = None
        self.fitted = False
        self.th_off = None         # tilt at which the flow stopped last (threshold now, lower bound)
        self.th_last_flow = None
        self.onset_rate = 0.0
        # dribble (calibration) bookkeeping
        self.drib_t = 0.0
        self.drib_abort = False
        self.drib_zero = 0
        self.drib_done = False
        self.drib_out0 = 0.0
        # pour bookkeeping
        self.wI = 0.0
        self.pour_t = 0.0
        self.pour_started = False
        self.pour_out0 = 0.0
        self.pour_target = 0.0
        self.pour_first_flow = False
        self.pour_n = 0
        self.lowflow_t = 0.0
        self.cut_done = False
        self.cut_th = None
        self.cut_zero = 0
        self.cut_t = 0.0
        self.qstar = 0.0
        self.hist = []             # recent (tilt, q) while pouring
        self.sat_mode = None       # None | 'test' | 'unwind'
        self.sat_t = 0.0
        self.sat_q0 = 0.0
        self.sat_cool = 0.0
        self.sat_n0 = 0
        self.q_lim = None          # flow the flask will not exceed, if it has such a limit

    # ---- observation
    def observe(self, th_f, th_h, flask_ml, flow):
        if self.v0 is None:
            self.v0 = float(flask_ml)
            self.prev_ml = float(flask_ml)
        dv = (self.prev_ml - float(flask_ml)) / self.dt
        self.prev_ml = float(flask_ml)
        flow = max(0.0, float(flow))
        self.q = flow if flow > 1e-9 else max(0.0, dv)
        self.out = max(0.0, self.v0 - float(flask_ml))
        self.active = (flow > 1e-6) or (dv > 1e-6)
        self.th_f = float(th_f)
        self.th_h = float(th_h)
        if self.active:
            self.th_last_flow = self.th_f
        else:
            self.last_zero_th = self.th_f

    def _add_point(self, w=1.0):
        self.pts.append([self.th_f, self.out, self.q, w])
        if len(self.pts) > 400:
            del self.pts[60:61]

    # ---- identification
    def fit(self):
        n = len(self.pts)
        if n == 0:
            return
        P = np.array(self.pts, dtype=float)
        th, out, q, w = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
        sa, sb = 1e-3, 3e-3
        lam = 1e-9
        ref = float(th[0])
        y = th - ref
        X = np.stack([np.ones(n), out * sa, q * sb], axis=1)
        lo = None if self.th_lo is None else self.th_lo - ref - 0.02 * DEG
        hi = None if self.th_hi is None else self.th_hi - ref + 0.02 * DEG
        best = None
        for c_mode in ("free", "lo", "hi"):
            if c_mode == "lo" and lo is None:
                continue
            if c_mode == "hi" and hi is None:
                continue
            for a_free in (True, False):
                for b_free in (True, False):
                    cols = []
                    yy = y.copy()
                    if c_mode == "free":
                        cols.append(0)
                    else:
                        yy = yy - (lo if c_mode == "lo" else hi)
                    if a_free:
                        cols.append(1)
                    if b_free:
                        cols.append(2)
                    sol = np.zeros(3)
                    if c_mode != "free":
                        sol[0] = lo if c_mode == "lo" else hi
                    if cols:
                        A = X[:, cols] * w[:, None]
                        reg = np.array([0.0 if c == 0 else lam for c in cols])
                        M = A.T @ X[:, cols] + np.diag(reg + 1e-15)
                        rhs = A.T @ yy
                        try:
                            z = np.linalg.solve(M, rhs)
                        except Exception:
                            continue
                        if not np.all(np.isfinite(z)):
                            continue
                        for c, v in zip(cols, z):
                            sol[c] = v
                    if sol[1] < -1e-12 or sol[2] < -1e-12:
                        continue
                    if lo is not None and sol[0] < lo - 1e-12:
                        continue
                    if hi is not None and sol[0] > hi + 1e-12:
                        continue
                    r = y - X @ sol
                    cost = float(np.sum(w * r * r) + lam * (sol[1] ** 2 + sol[2] ** 2))
                    if best is None or cost < best[0]:
                        best = (cost, sol)
        if best is None:
            return
        sol = best[1]
        self.th00 = ref + float(sol[0])
        self.a = _clip(float(sol[1]) * sa, 0.0, 0.02)
        self.b = _clip(float(sol[2]) * sb, 0.0, 0.03)
        self.fitted = True

    # ---- phase: creep up until the first drops
    @staticmethod
    def creep_rate(th):
        d = th / DEG
        if d < 62.0:
            return 8.0 * DEG
        if d < 77.0:
            return 5.0 * DEG
        if d < 85.5:
            return 1.5 * DEG
        if d < 87.0:
            return 1.0 * DEG
        if d < 91.5:
            return 0.5 * DEG
        return 1.0 * DEG

    def step_creep(self):
        """Advance the tilt one step. Returns True when flow has started."""
        if self.active:
            self.th_lo = self.last_zero_th if self.last_zero_th is not None else self.th_f - 0.1 * DEG
            self.th_hi = self.th_f
            self._add_point()
            self.drib_t = 0.0
            self.drib_abort = False
            self.drib_zero = 0
            self.drib_done = False
            self.drib_out0 = 0.0
            self.th_cmd = self.th_h          # stop advancing: hold where the hand is now
            return True
        w = self.creep_rate(self.th_f)
        self.onset_rate = w
        # do not let the command run away from the hand
        self.th_cmd = min(self.th_cmd + w * self.dt, self.th_h + 2.5 * DEG)
        return False

    def step_dribble(self):
        """Small identification experiment right after the first drops. Returns True when over."""
        self.drib_t += self.dt
        if self.active:
            self._add_point()
            self.drib_zero = 0
        else:
            self.drib_zero += 1
            if self.drib_zero == 1 and (self.drib_abort or self.drib_t > 0.20):
                self.th_off = self.th_f
        if not self.drib_abort and (self.out > 0.45 or self.q > 3.0):
            self.drib_abort = True
            self.th_cmd = min(self.th_cmd, self.th_h - 0.15 * DEG)
        if self.drib_abort:
            self.th_cmd -= _clip(1.5 + 1.5 * self.q, 1.5, 12.0) * DEG * self.dt
            self.th_cmd = max(self.th_cmd, self.th_h - 3.0 * DEG)
            if self.drib_zero >= 2:
                return self._end_dribble()
            if self.drib_t > 1.5:
                return self._end_dribble()
            return False
        if self.drib_t <= 0.08:
            pass                                      # hold
        elif self.drib_t <= 0.20:
            self.th_cmd += 0.12 * DEG * self.dt       # micro creep
        else:
            self.th_cmd -= 0.40 * DEG * self.dt       # slow reverse until the flow stops
            if self.drib_zero >= 2 or self.drib_t > 0.9:
                return self._end_dribble()
        return False

    def _end_dribble(self):
        if self.th_off is None:
            self.th_off = self.th_f
        if self.th_last_flow is not None:
            mid = 0.5 * (min(self.th_off, self.th_last_flow) + self.th_last_flow)
            self.pts.append([mid, self.out, 0.0, 1.0])     # a point of the threshold line
        self.fit()
        self.drib_done = True
        return True

    # ---- phase: servo the flask tilt to a target (observed), proportional rate
    def step_servo(self, target, gain=6.0, wmax=8.0 * DEG):
        w = _clip(gain * (target - self.th_f), -wmax, wmax)
        self.th_cmd += w * self.dt
        self.th_cmd = _clip(self.th_cmd, self.th_h - 3.0 * DEG, self.th_h + 3.0 * DEG)

    # ---- phase: pour
    def start_pour(self, target_out):
        self.pour_started = True
        self.pour_t = 0.0
        self.pour_out0 = self.out
        self.pour_target = float(target_out)
        self.pour_first_flow = False
        self.pour_n = 0
        self.wI = 0.0
        self.lowflow_t = 0.0
        self.cut_done = False
        self.hist = []
        self.sat_mode = None
        self.sat_cool = 0.0
        self.q_lim = None

    def stop_time(self):
        """Seconds the flow keeps going after the cut (sampling + response + tilting back)."""
        return 0.05 + 0.5 * self.b * self.q / W_CUT

    def poured(self):
        return self.out - self.pour_out0

    def step_pour(self, target_out=None, hurry=False):
        """One step of the dosing controller. Returns True when it is time to cut."""
        if target_out is not None:
            self.pour_target = float(target_out)
        self.pour_t += self.dt
        rem = self.pour_target - self.poured()
        if self.active:
            if self.sat_mode is None:
                self._add_point()
            self.pour_n += 1
            if not self.pour_first_flow:
                self.pour_first_flow = True
            if self.pour_n >= 2 and self.sat_mode is None:
                self.fit()
        self.hist.append((self.th_f, self.q))
        if len(self.hist) > 12:
            del self.hist[0]
        a, b = self.a, self.b
        if not self.fitted or (a <= 0.0 and b <= 0.0):
            a, b = 2e-4, 1e-3
        qs = _clip(rem / T_TAPER, Q_MIN, Q_MAX_LATE if hurry else Q_MAX)
        if hurry:
            qs = max(qs, 8.0)
        if self.q_lim is not None:
            qs = min(qs, self.q_lim)
        self.qstar = qs
        # time to stop?  (the flow keeps going for a moment after the cut)
        if rem <= self.q * self.stop_time() + 0.30:
            return True
        # ---- does the flow still answer to tilt?  (a flask may have a top flow rate)
        self.sat_cool = max(0.0, self.sat_cool - self.dt)
        if self.sat_mode == "test":
            self.sat_t += self.dt
            if self.sat_t >= 0.08 - 1e-9:
                if self.q >= 0.90 * self.sat_q0:
                    self.sat_mode = "unwind"      # flow did not care: we are past the top rate
                    self.sat_t = 0.0
                    self.sat_q0 = self.q
                else:
                    self.sat_mode = None          # flow follows the tilt *rate*: push harder
                    self.sat_cool = 0.5
                    self.wI += a * qs * _clip(qs / max(self.sat_q0, 0.5) - 1.0, 0.0, 1.5)
            return False
        if self.sat_mode == "unwind":
            self.sat_t += self.dt
            self.th_cmd -= 6.0 * DEG * self.dt
            self.th_cmd = max(self.th_cmd, self.th_h - 3.0 * DEG)
            if self.q < 0.96 * self.sat_q0 or self.sat_t > 0.8:
                self.q_lim = 0.92 * self.sat_q0
                self.sat_mode = None
                self.sat_cool = 0.3
                self.wI = 0.0
                self.th_cmd = self.th_h           # stop unwinding here
                del self.pts[self.sat_n0:]
                self.fit()
            return False
        if (self.pour_first_flow and self.pour_n >= 10 and self.sat_cool <= 0.0 and len(self.hist) >= 9
                and self.q > 1.0 and self.q < 0.88 * qs):
            th8, q8 = self.hist[-9]
            dth = self.th_f - th8
            dq = self.q - q8
            stalled = dth > 0.15 * DEG and dq < 0.04 * self.q + 0.15
            if stalled and self.fitted and self.b > 1e-5:
                stalled = dq < 0.35 * dth / self.b        # far less than the tilt should have given
            if stalled:
                self.sat_mode = "test"
                self.sat_t = 0.0
                self.sat_q0 = self.q
                self.sat_n0 = max(0, len(self.pts) - 8)
                self.th_cmd = self.th_h           # hold the tilt and watch the flow
                return False
        err = qs - self.q
        kp = KAPPA_P * b
        if self.pour_n < 6:
            kp *= 0.6
        w = kp * err + a * qs + self.wI
        if self.pour_first_flow:
            self.wI = _clip(self.wI + KAPPA_I * a * err * self.dt, -2.0 * a * Q_MAX, 2.0 * a * Q_MAX)
        if self.q > 1.6 * qs:
            w = min(w, 0.0)
        # not enough flow for a while: search upward faster and faster
        if self.q < 0.5 * qs:
            self.lowflow_t += self.dt
        else:
            self.lowflow_t = max(0.0, self.lowflow_t - 2 * self.dt)
        if not self.pour_first_flow:
            # run up to just under the last known pouring tilt, then keep going gently
            th_app = (self.th_off if self.th_off is not None else self.th_f) - 0.05 * DEG
            w_app = _clip(12.0 * (th_app - self.th_f), 2.5 * DEG, 15.0 * DEG)
            w_search = (0.6 + 2.5 * max(0.0, self.pour_t - 0.35)) * DEG
            if self.th_f < th_app:
                w = max(w_app, min(w, 2.0 * DEG))
            else:
                w = max(min(w, 2.0 * DEG), w_search)
        elif self.lowflow_t > 0.25:
            w = max(w, (0.4 + 3.0 * (self.lowflow_t - 0.25)) * DEG)
        w = _clip(w, -W_BACK_MAX, W_FWD_LATE if hurry else W_FWD_MAX)
        self.th_cmd += w * self.dt
        self.th_cmd = _clip(self.th_cmd, self.th_h - 4.0 * DEG, self.th_h + 4.0 * DEG)
        return False

    # ---- phase: cut the flow
    def start_cut(self):
        back = min(2.0 * self.b * self.q + 1.0 * DEG, 4.0 * DEG)
        self.cut_th = self.th_f
        self.th_cmd = min(self.th_cmd, self.th_h - back)
        self.cut_zero = 0
        self.cut_t = 0.0
        self.cut_done = False
        self.th_stop = None

    def step_cut(self):
        """Tilt back fast. Returns True once no agar has left the flask for two steps."""
        self.cut_t += self.dt
        if self.active:
            self.cut_zero = 0
        else:
            self.cut_zero += 1
            if self.cut_zero == 1:
                self.th_stop = self.th_f
        self.th_cmd -= W_CUT * self.dt
        self.th_cmd = max(self.th_cmd, self.th_h - 8.0 * DEG)
        if self.cut_zero >= 2 or self.cut_t > 1.5:
            if self.th_stop is None:
                self.th_stop = self.th_f
            self.cut_done = True
            return True
        return False


# ----------------------------------------------------------------------------- episode
def reset(info):
    S.clear()
    S["info"] = info
    S["dt"] = float(info.get("control_dt_s", DT))
    lab = info.get("labware", {})
    fl = lab.get("flask", {})
    di = lab.get("dish", {})
    S["H"] = float(fl.get("height_m", 0.18))
    S["RB"] = float(fl.get("base_radius_m", 0.0525))
    S["RN"] = float(fl.get("neck_outer_radius_m", 0.017))
    S["skirt"] = float(di.get("lid_height_m", 0.0075))
    S["r_in"] = float(di.get("inner_radius_m", 0.0426))
    S["r_lid"] = float(di.get("lid_outer_radius_m", 0.04575))
    arms = info.get("arms", {})
    S["lid_contact"] = float(arms.get("lid", {}).get("grip_at_contact_m", 0.0338))
    S["pour_contact"] = float(arms.get("pour", {}).get("grip_at_contact_m", 0.0096))
    S["brain"] = TiltBrain(S["dt"])
    S["init"] = False
    S["last_action"] = None
    try:
        S["max_open"] = float(info.get("numbers", {}).get("max_open_s", MAX_OPEN_S))
    except Exception:
        S["max_open"] = MAX_OPEN_S


def _defaults():
    S["info"] = {}
    S["dt"] = DT
    S["H"], S["RB"], S["RN"] = 0.18, 0.0525, 0.017
    S["skirt"], S["r_in"], S["r_lid"] = 0.0075, 0.0426, 0.04575
    S["lid_contact"], S["pour_contact"] = 0.0338, 0.0096
    S["brain"] = TiltBrain(DT)
    S["last_action"] = None
    S["max_open"] = MAX_OPEN_S


def _first(obs):
    """Everything that is fixed for the episode, from the first observation."""
    a = obs["arms"]
    o = obs["objects"]
    S["p_q0"] = np.array(a["pour"]["tool_quat"], dtype=float)
    S["p_R0"] = _q2R(S["p_q0"])
    S["p_start"] = np.array(a["pour"]["tool_pos"], dtype=float)
    S["l_quat"] = np.array(a["lid"]["tool_quat"], dtype=float)
    S["l_start"] = np.array(a["lid"]["tool_pos"], dtype=float)
    S["dish0"] = np.array(o["dish_base"]["pos"], dtype=float)
    S["lid0"] = np.array(o["dish_lid"]["pos"], dtype=float)
    S["flask0"] = np.array(o["flask"]["pos"], dtype=float)
    S["flame"] = np.array(o["flame"], dtype=float)
    # pour geometry: hand axis (horizontal), pour direction m (flask -> dish), tilt axis n
    az = S["p_R0"][:, 2].copy()
    az[2] = 0.0
    az = _unit(az)
    m = np.cross(ZAX, az)
    d = S["dish0"] - S["flask0"]
    d[2] = 0.0
    if float(np.dot(m, d)) < 0:
        m = -m
    S["m"] = _unit(m)
    S["n"] = _unit(np.cross(ZAX, S["m"]))      # rotating about n by +th tips `up` towards m
    S["a_hand"] = az
    # lid: carry direction = the finger axis of the lid hand, on the side of the lid arm's base
    try:
        base = np.array(S["info"]["arms"]["lid"]["base_xy"], dtype=float)
        e = np.array([base[0] - S["dish0"][0], base[1] - S["dish0"][1], 0.0])
    except Exception:
        e = -S["n"]
    fy = _q2R(S["l_quat"])[:, 1].copy()
    fy[2] = 0.0
    fy = _unit(fy)
    if float(np.dot(fy, e)) < 0:
        fy = -fy
    S["e_away"] = fy
    # grasp constants, nominal until measured
    S["c_u"] = S["H"] - (S["p_start"][2] - S["flask0"][2])
    S["c_p"] = S["RN"]
    S["c_n"] = 0.0
    S["delta"] = 0.0
    S["grasped"] = False
    S["corr"] = np.zeros(3)
    S["xi_bias"] = 0.0
    # state machines
    S["pa"] = "approach"
    S["pa_t0"] = 0.0
    S["la"] = "park"
    S["la_t0"] = 0.0
    S["p_cmd_pos"] = S["p_start"].copy()
    S["p_cmd_quat"] = S["p_q0"].copy()
    S["p_grip"] = 0.035
    S["l_cmd_pos"] = S["l_start"].copy()
    S["l_grip"] = 0.04
    S["lid_trim"] = np.zeros(3)
    S["lid_d"] = np.zeros(2)
    S["open_time"] = 0.0
    S["tau_est"] = 0.10
    S["t_close"] = 0.70 + 6.8 * 0.10
    S["flags"] = {"lid_parked": False, "flask_clear": False, "lid_ready": False, "pa_ready": False,
                  "pour_done": False, "exit_t0": None, "abort": False}
    S["init"] = True


# ------------------------------------------------------------------ geometry of the held flask
def _u(th):
    return math.cos(th) * ZAX + math.sin(th) * S["m"]


def _p(th):
    return math.cos(th) * S["m"] - math.sin(th) * ZAX


def _lip_z(th, lamp=True):
    """Lip height: the flask's lowest point stays FLASK_CLEAR_Z above the bench, and while the
    hand (as a box) could reach over the lamp (low tilt, near the dish) its underside stays
    3.5 cm above it."""
    c, s = math.cos(th), math.sin(th)
    z = max(LIP_Z_POUR, FLASK_CLEAR_Z + S["H"] * c + (S["RB"] - S["RN"]) * s)
    if not lamp:
        return z
    under = (HAND_HALF_Y - S["c_p"]) * abs(s) + (HAND_HALF_X + S["c_u"]) * abs(c)   # lip above box underside
    z_lamp = float(S["flame"][2]) + 0.035 + under
    w = _clip((72.0 * DEG - th) / (6.0 * DEG), 0.0, 1.0)
    return z + w * max(0.0, z_lamp - z)


def _xi_pour(th):
    """Lip offset from the dish centre (towards the flask side), capped by the flame radius."""
    dCF = float(np.dot(S["dish0"] - S["flame"], -S["m"]))
    cap = FLAME_MAX - dCF - S["RN"] * max(math.cos(th), 0.0)
    return min(LIP_XI + S.get("xi_bias", 0.0), cap)


def _lip_xy(xi, eta=LIP_ETA):
    return S["dish0"] - S["m"] * xi + S["n"] * eta


def _xi_wait(th_d):
    """Lip offset (flask side) at which the pour hand, as a box, stays 3.5 cm off the lid hand."""
    hw = HAND_HALF_Y * abs(math.cos(th_d)) + HAND_HALF_X * abs(math.sin(th_d))
    g = S["c_u"] * math.sin(th_d) + S["c_p"] * math.cos(th_d)      # tool point behind the lip
    return HAND_HALF_X + 0.035 + hw - g


def _tool_for(L, th_d, th_h):
    """Tool pose that puts the lip at L with flask tilt th_d (hand tilt th_h)."""
    off = S["c_u"] * _u(th_d) + S["c_p"] * _p(th_d) + S["c_n"] * S["n"]
    pos = np.asarray(L, dtype=float) - off
    q = _R2q(_rot(S["n"], th_h) @ S["p_R0"])
    if float(np.dot(q, S["p_cmd_quat"])) < 0:
        q = -q
    return pos, q


def _set_pour_pose(xi, th_h):
    """Command the pour hand so that the lip is over the dish at offset xi, at the scheduled height."""
    th_d = th_h + S["delta"]
    L = _lip_xy(xi)
    L[2] = _lip_z(th_d)
    S["p_cmd_pos"], S["p_cmd_quat"] = _tool_for(L + S["corr"], th_d, th_h)
    return L


def _derive(obs):
    """Quantities derived from the observation, used by both state machines."""
    D = {}
    a = obs["arms"]
    o = obs["objects"]
    D["t"] = float(obs["t"])
    D["p_pos"] = np.array(a["pour"]["tool_pos"], dtype=float)
    D["p_R"] = _q2R(a["pour"]["tool_quat"])
    D["p_open"] = float(a["pour"].get("opening", 0.0))
    D["l_pos"] = np.array(a["lid"]["tool_pos"], dtype=float)
    D["lid"] = np.array(o["dish_lid"]["pos"], dtype=float)
    D["dish"] = np.array(o["dish_base"]["pos"], dtype=float)
    D["flask"] = np.array(o["flask"]["pos"], dtype=float)
    D["up"] = _unit(np.array(o["flask"]["up"], dtype=float))
    D["seated"] = bool(obs.get("lid_seated", True))
    liq = obs["liquid"]
    D["dish_ml"] = float(liq["dish_ml"])
    D["flask_ml"] = float(liq["flask_ml"])
    D["spilled"] = float(liq["spilled_ml"])
    D["flow"] = float(liq["flow_ml_s"])
    m = S["m"]
    # tilt of the flask and of the hand, in the pour plane
    D["th_f"] = math.atan2(float(np.dot(D["up"], m)), float(np.dot(D["up"], ZAX)))
    v = (D["p_R"] @ S["p_R0"].T) @ ZAX
    D["th_h"] = math.atan2(float(np.dot(v, m)), float(np.dot(v, ZAX)))
    # lip (lowest point of the rim) from the observed flask pose
    pf = math.cos(D["th_f"]) * m - math.sin(D["th_f"]) * ZAX
    D["pf"] = pf
    D["lip"] = D["flask"] + S["H"] * D["up"] + S["RN"] * pf
    # the pour hand as a box: how far it stays on the flask side, how far it reaches to the lid arm
    C = S["dish0"]
    R = D["p_R"]
    half_z = (HAND_BACK + 0.022) * 0.5
    zc = D["p_pos"] + R[:, 2] * (0.022 - HAND_BACK) * 0.5

    def ext(d):
        return (HAND_HALF_X * abs(float(np.dot(R[:, 0], d))) + HAND_HALF_Y * abs(float(np.dot(R[:, 1], d)))
                + half_z * abs(float(np.dot(R[:, 2], d))))

    D["p_xi_edge"] = float(np.dot(zc - C, -m)) - ext(m)
    D["p_eta_max"] = float(np.dot(zc - C, S["e_away"])) + ext(S["e_away"])
    D["lip_xi"] = float(np.dot(D["lip"] - C, -m))
    rimc = D["flask"] + S["H"] * D["up"]
    D["lip_flame"] = max(float(np.linalg.norm((D["lip"] - S["flame"])[:2])),
                         float(np.linalg.norm((rimc - S["flame"])[:2])))
    # lid hand (thin along the pour direction, wide along the carry direction)
    D["l_eta"] = float(np.dot(D["l_pos"] - C, S["e_away"]))
    D["l_xi_max"] = float(np.dot(D["l_pos"] - C, -m)) + HAND_HALF_X
    D["lid_lift"] = float(D["lid"][2] - S["lid0"][2])
    D["lid_eta"] = float(np.dot(D["lid"] - C, S["e_away"]))
    return D


# ------------------------------------------------------------------ pour arm
def _pa_set(state, t):
    S["pa"] = state
    S["pa_t0"] = t


def _measure_grasp(D, alpha):
    """Where the lip sits relative to the tool point, in the flask's own (tilt plane) axes."""
    v = D["lip"] - D["p_pos"]
    S["c_u"] += alpha * (float(np.dot(v, D["up"])) - S["c_u"])
    S["c_p"] += alpha * (float(np.dot(v, D["pf"])) - S["c_p"])
    S["c_n"] += alpha * (float(np.dot(v, S["n"])) - S["c_n"])
    S["delta"] += alpha * ((D["th_f"] - D["th_h"]) - S["delta"])


def _lip_trim(D, L, gain):
    """Slow integral trim of the lip position (only used while the hand is nearly still)."""
    e = np.asarray(L, dtype=float) - D["lip"]
    S["corr"] = np.clip(S["corr"] + gain * e, -0.006, 0.006)


def _pour_step(D):
    """Dose control with the open-time budget in mind. Returns True when it is time to cut."""
    br = S["brain"]
    lost = max(0.0, D["spilled"] - S.get("pour_spill0", 0.0))      # agar that missed the dish
    if lost > 0.4 and S["xi_bias"] == 0.0:
        S["xi_bias"] = 0.008          # the stream overshoots: pull the lip back as far as allowed
    dish0 = S.get("pour_dish0", 0.0)
    open_t = S["open_time"]
    # the stream must have stopped by `deadline` for the lid to be back in time
    deadline = S["max_open"] - S["t_close"] - 0.30
    rem = TARGET_DISH_ML - dish0 + min(lost, 2.0) - br.poured()
    late = open_t + rem / max(br.q, 15.0) + 0.25 > deadline
    target_dish = TARGET_DISH_ML
    if late:
        target_dish = min(TARGET_DISH_ML, 22.3)
    tgt_out = target_dish - dish0 + min(lost, 2.0)
    done = br.step_pour(tgt_out, hurry=late)
    if not done and open_t + br.stop_time() >= deadline:
        if dish0 + br.poured() - lost >= MIN_OK_DISH_ML:
            return True
    return done


def _start_return(D, t):
    br = S["brain"]
    S["ret_L0"] = _lip_xy(S.get("xi_cmd", D["lip_xi"])) + S["corr"]
    S["ret_th0"] = br.th_cmd
    home = np.array([S["flask0"][0], S["flask0"][1], 0.0])
    S["home_lip"] = home + S["m"] * S["RN"] + ZAX * (S["flask0"][2] + FLASK_CLEAR_Z + S["H"])
    _pa_set("return", t)


def _pour_arm(D):
    t = D["t"]
    dt = S["dt"]
    br = S["brain"]
    fl = S["flags"]
    st = S["pa"]
    te = t - S["pa_t0"]

    if S["grasped"]:
        _measure_grasp(D, 0.15)

    # ---------------- approach the neck, close, lift
    if st == "approach":
        tgt = np.array([S["flask0"][0], S["flask0"][1], S["p_start"][2]])
        s = float(np.dot(tgt - S["p_start"], S["a_hand"]))
        tgt = S["p_start"] + S["a_hand"] * s           # along the hand axis, up to the flask axis
        S["p_grasp_pos"] = tgt
        S["p_cmd_pos"] = S["p_start"] + (tgt - S["p_start"]) * _smooth((te - 0.35) / 1.2)
        S["p_grip"] = 0.035
        if te >= 1.80:
            _pa_set("close", t)
    elif st == "close":
        c = S["pour_contact"]
        if te < 0.45:
            S["p_grip"] = 0.035 + (c + 0.0006 - 0.035) * _smooth(te / 0.45)
        else:
            S["p_grip"] = max(0.0, (c + 0.0006) * (1 - _smooth((te - 0.45) / 0.2)))
        if te >= 1.0:
            S["grasped"] = True
            _measure_grasp(D, 1.0)
            _pa_set("lift", t)
    elif st == "lift":
        S["p_grip"] = 0.0
        S["p_cmd_pos"] = S["p_grasp_pos"] + ZAX * FLASK_CLEAR_Z * _smooth(te / 0.7)
        if te >= 0.95 and fl["lid_parked"]:
            if D["flask"][2] - S["flask0"][2] < 0.5 * FLASK_CLEAR_Z:
                # the flask did not come up with the hand: do not go on
                fl["abort"] = True
                S["grasped"] = False
                _pa_set("release", t)
            else:
                _measure_grasp(D, 1.0)
                br.th_cmd = D["th_h"]
                S["tr_L0"] = D["lip"].copy()
                S["tr_th0"] = br.th_cmd
                _pa_set("transport", t)
    # ---------------- carry over the closed dish, tilting to 50 deg
    elif st == "transport":
        T = 2.3
        s = _smooth(te / T)
        br.th_cmd = S["tr_th0"] + (50.0 * DEG - S["delta"] - S["tr_th0"]) * s
        th_d = br.th_cmd + S["delta"]
        L = S["tr_L0"] + (_lip_xy(_xi_pour(th_d)) - S["tr_L0"]) * s
        L[2] = _lip_z(th_d)
        S["p_cmd_pos"], S["p_cmd_quat"] = _tool_for(L, th_d, br.th_cmd)
        if te >= T + 0.2:
            S["corr"] = np.zeros(3)
            _pa_set("creep", t)
    # ---------------- find the pouring tilt (lid still on, lip over the dish, next to the flame)
    elif st in ("creep", "dribble", "backoff"):
        if st == "creep":
            if br.step_creep():
                _pa_set("dribble", t)
            elif D["th_f"] > 112.0 * DEG or t > 40.0:
                fl["abort"] = True
                S["th_wait"] = D["th_f"] - 6.0 * DEG
                _pa_set("backoff", t)
        elif st == "dribble":
            if br.step_dribble():
                S["th_wait"] = br.th_off - 1.5 * DEG
                _pa_set("backoff", t)
        else:
            br.step_servo(S["th_wait"], gain=6.0, wmax=8.0 * DEG)
            if (te >= 0.2 and abs(D["th_f"] - S["th_wait"]) < 0.25 * DEG) or te > 1.2:
                S["xi_from"] = _xi_pour(br.th_cmd + S["delta"])
                S["xi_cmd"] = S["xi_from"]
                if fl["abort"]:
                    _start_return(D, t)
                else:
                    _pa_set("retreat", t)
        th_d = br.th_cmd + S["delta"]
        L = _set_pour_pose(_xi_pour(th_d), br.th_cmd)
        if st != "backoff":
            _lip_trim(D, L, 0.04)
    # ---------------- retreat and wait for the lid to be taken off
    elif st in ("retreat", "wait"):
        br.step_servo(S["th_wait"], gain=6.0, wmax=6.0 * DEG)
        th_d = br.th_cmd + S["delta"]
        xi_w = _xi_wait(th_d)
        if st == "retreat":
            xi = S["xi_from"] + (xi_w - S["xi_from"]) * _smooth(te / 0.8)
            if te >= 0.9:
                _pa_set("wait", t)
        else:
            xi = xi_w
            fl["pa_ready"] = (te >= 0.3 and abs(D["th_f"] - S["th_wait"]) < 0.3 * DEG) or te > 2.5
            lid_off = (not D["seated"]) and D["lid_lift"] >= 0.005 and D["lid_eta"] >= 0.055
            if fl["abort"]:
                _start_return(D, t)                   # the dish could not be opened: take the flask home
                return
            if S["la"] in ("away", "hold") and D["l_eta"] >= 0.065 and lid_off:
                # the lid is on its way out: go in
                S["xi_from"] = xi_w
                S["enter_T"] = 0.40
                S["pour_dish0"] = D["dish_ml"]
                S["pour_spill0"] = D["spilled"]
                br.start_pour(TARGET_DISH_ML - D["dish_ml"])
                S["pouring"] = False
                fl["pa_ready"] = False
                _pa_set("enter", t)
        S["xi_cmd"] = xi
        fl["flask_clear"] = D["p_xi_edge"] >= HAND_HALF_X + 0.030
        _set_pour_pose(xi, br.th_cmd)
    # ---------------- go in, pour, cut
    elif st in ("enter", "pour", "cut"):
        xi_p = _xi_pour(D["th_f"])
        if st == "enter":
            xi_t = S["xi_from"] + (xi_p - S["xi_from"]) * _led(te / S["enter_T"], S["enter_T"])
        else:
            xi_t = xi_p
        # never run into the lid hand: on the way in, stay behind the line until it is out of
        # the way sideways (once the pour has started the lid hand is parked and stays there)
        y_sep = (D["l_eta"] - HAND_HALF_Y) >= (D["p_eta_max"] + 0.012)
        if st == "enter" and not S["pouring"] and not y_sep:
            xi_t = max(xi_t, D["l_xi_max"] + 0.012 + (D["lip_xi"] - D["p_xi_edge"]))
        S["xi_cmd"] = _toward(S["xi_cmd"], xi_t, 0.50 * dt)
        if st == "enter":
            if not S["pouring"]:
                arrived = te >= S["enter_T"] + 0.5 and abs(S["xi_cmd"] - xi_p) < 1e-4
                near = D["lip_xi"] <= 0.033 and D["lip_flame"] <= FLAME_GO
                if y_sep and (near or arrived):
                    S["pouring"] = True        # lip well inside the dish, lid out of the way
            if S["pouring"]:
                if _pour_step(D):
                    br.start_cut()
                    _pa_set("cut", t)
                elif te >= S["enter_T"] + 0.1:
                    _pa_set("pour", t)
            else:
                br.step_servo(br.th_off - 0.3 * DEG, gain=6.0, wmax=6.0 * DEG)
        elif st == "pour":
            if _pour_step(D):
                br.start_cut()
                _pa_set("cut", t)
        else:
            if br.step_cut():
                fl["pour_done"] = True
                fl["exit_t0"] = t
                S["xi_from"] = S["xi_cmd"]
                S["th_exit"] = min(D["th_f"], br.th_stop) - 2.5 * DEG
                _pa_set("exit", t)
        _set_pour_pose(S["xi_cmd"], br.th_cmd)
    # ---------------- get out of the lid's way
    elif st == "exit":
        br.step_servo(S["th_exit"], gain=6.0, wmax=20.0 * DEG)
        th_d = br.th_cmd + S["delta"]
        xi_w = _xi_wait(th_d)
        S["xi_cmd"] = S["xi_from"] + (xi_w - S["xi_from"]) * _led(te / 0.36, 0.36)
        _set_pour_pose(S["xi_cmd"], br.th_cmd)
        if te >= 0.6:
            _start_return(D, t)
    # ---------------- bring the flask home
    elif st == "return":
        T = 2.6
        s_pos = _smooth(te / (0.7 * T))
        s_th = _smooth((te - 0.3 * T) / (0.7 * T))
        br.th_cmd = S["ret_th0"] + (0.0 - S["delta"] - S["ret_th0"]) * s_th
        th_d = br.th_cmd + S["delta"]
        L = S["ret_L0"] + (S["home_lip"] - S["ret_L0"]) * s_pos
        L[2] = _lip_z(th_d, lamp=False)          # by the time it is upright the flask is far from the lamp
        S["p_cmd_pos"], S["p_cmd_quat"] = _tool_for(L, th_d, br.th_cmd)
        if te >= T + 0.2:
            S["low_z"] = FLASK_CLEAR_Z
            _pa_set("lower", t)
    elif st == "lower":
        br.step_servo(0.0, gain=3.0, wmax=3.0 * DEG)
        th_d = br.th_cmd + S["delta"]
        rest = S["flask0"][2]
        zf = D["flask"][2] - rest                       # observed height of the foot
        if zf > 0.0025:
            speed = 0.05 if zf > 0.012 else 0.012
            S["low_z"] = max(S["low_z"] - speed * dt, -0.004)
        L = S["home_lip"].copy()
        L[2] = rest + S["low_z"] + S["H"] * math.cos(th_d) - S["RN"] * math.sin(th_d)
        S["p_cmd_pos"], S["p_cmd_quat"] = _tool_for(L, th_d, br.th_cmd)
        if (zf <= 0.0025 and te > 0.5) or te > 6.0:
            _pa_set("release", t)
    elif st == "release":
        S["p_grip"] = 0.035 * _smooth(te / 0.4)
        if te >= 0.8:
            S["grasped"] = False
            S["rel_pos"] = S["p_cmd_pos"].copy()
            hz = D["p_R"][:, 2].copy()
            hz[2] = 0.0
            S["rel_hand"] = _unit(hz)
            _pa_set("backaway", t)
    elif st == "backaway":
        S["p_grip"] = 0.035
        S["p_cmd_pos"] = S["rel_pos"] - S["rel_hand"] * 0.10 * _smooth(te / 1.0)
        if te >= 1.2:
            _pa_set("done", t)


# ------------------------------------------------------------------ lid arm
def _la_set(state, t):
    S["la"] = state
    S["la_t0"] = t


def _lid_centring(D):
    """Centre the held lid on the dish from what is observed. The trim only integrates a steady
    offset (while the hand is still arriving, the offset is closing by itself). Returns how far
    the offset moved since the last step."""
    err = D["dish"][:2] - D["lid"][:2]
    prev = S.get("err_prev")
    S["err_prev"] = err.copy()
    if prev is None:
        return 1.0
    move = float(np.linalg.norm(err - prev))
    if move < 0.00008:
        g = 0.8 if float(np.linalg.norm(err)) > 0.0007 else 0.15     # a big steady offset: take it out in one go
        S["lid_trim"][:2] = np.clip(S["lid_trim"][:2] + g * err, -0.008, 0.008)
    return move


def _lid_arm(D):
    t = D["t"]
    dt = S["dt"]
    fl = S["flags"]
    st = S["la"]
    te = t - S["la_t0"]
    e = S["e_away"]
    grip_closed = S["lid_contact"] - 0.004
    z_grasp = S["lid0"][2] + 0.6 * S["skirt"]      # pads around the lid's skirt
    z_pre = z_grasp + 0.030

    if st == "park":
        P1 = np.array([S["lid0"][0], S["lid0"][1], z_pre]) + e * LID_PARK
        S["l_cmd_pos"] = S["l_start"] + (P1 - S["l_start"]) * _smooth(te / 1.0)
        S["l_park"] = P1
        S["l_grip"] = 0.04
        if te >= 1.1:
            fl["lid_parked"] = True
            _la_set("parked", t)
    elif st == "parked":
        if fl["abort"]:
            _la_set("done", t)
        elif fl["flask_clear"] and S["pa"] in ("retreat", "wait"):
            S["l_above"] = np.array([D["lid"][0], D["lid"][1], z_pre])
            _la_set("to_above", t)
    elif st == "to_above":
        lag = float(np.linalg.norm((S["l_cmd_pos"] - D["l_pos"])[:2]))      # last command vs where the hand is
        S["lag_max"] = max(S.get("lag_max", 0.0), lag)
        S["l_cmd_pos"] = S["l_park"] + (S["l_above"] - S["l_park"]) * _smooth(te / 0.85)
        if te >= 0.95:
            v_peak = 1.5 * float(np.linalg.norm((S["l_above"] - S["l_park"])[:2])) / 0.85
            if v_peak > 0.05:
                S["tau_est"] = _clip(1.05 * (S["lag_max"] / v_peak + dt), 0.05, 0.30)
            # time from the end of the stream to the lid back on its seat, for this arm
            S["t_close"] = 0.70 + 6.8 * S["tau_est"]
            S["l_down"] = np.array([D["lid"][0], D["lid"][1], z_grasp])
            S["lid_trim"] = np.zeros(3)
            _la_set("descend", t)
    elif st == "descend":
        S["l_cmd_pos"] = S["l_above"] + (S["l_down"] - S["l_above"]) * _smooth(te / 0.7)
        if te >= 0.7:
            # line the hand up with the lid before closing (horizontal only)
            err = D["lid"][:2] - D["l_pos"][:2]
            S["lid_trim"][:2] = np.clip(S["lid_trim"][:2] + 0.12 * err, -0.004, 0.004)
        if te >= 1.0:
            _la_set("close", t)
    elif st == "close":
        S["l_grip"] = grip_closed
        if te >= 0.6:
            fl["lid_ready"] = True
            _la_set("ready", t)
    elif st == "ready":
        S["l_grip"] = grip_closed
        if fl["pa_ready"] and te >= 0.1:
            S["l_lift0"] = S["l_cmd_pos"].copy()
            _la_set("lift", t)
    elif st == "lift":
        S["l_cmd_pos"] = S["l_lift0"] + ZAX * LID_LIFT_OUT * _smooth(te / 0.16)
        if D["lid_lift"] >= 0.0075:
            S["l_side0"] = S["l_lift0"] + ZAX * LID_LIFT_OUT
            S["l_lift_te"] = te
            _la_set("away", t)
        elif te > 0.6:
            # the lid did not come up with the hand: let go, take it again (once), else give up
            S["lift_fail"] = S.get("lift_fail", 0) + 1
            S["l_grip"] = 0.04
            S["l_rg0"] = S["l_cmd_pos"].copy()
            if S["lift_fail"] <= 1:
                S["l_down"] = np.array([D["lid"][0], D["lid"][1], z_grasp])
                S["lid_trim"] = np.zeros(3)
                _la_set("regrip", t)
            else:
                fl["abort"] = True
                S["l_rise0"] = S["l_cmd_pos"].copy()
                _la_set("rise", t)
    elif st == "regrip":
        S["l_grip"] = 0.04
        S["l_cmd_pos"] = S["l_rg0"] + (S["l_down"] - S["l_rg0"]) * _smooth((te - 0.3) / 0.5)
        if te >= 0.8:
            err = D["lid"][:2] - D["l_pos"][:2]
            S["lid_trim"][:2] = np.clip(S["lid_trim"][:2] + 0.12 * err, -0.004, 0.004)
        if te >= 1.1:
            _la_set("close", t)
    elif st == "away":
        x = te / LID_T_OUT
        prog = _led(x, LID_T_OUT)
        P = S["l_side0"] + e * LID_AWAY * prog
        P[2] = S["l_lift0"][2] + LID_LIFT_OUT * _smooth((te + S["l_lift_te"]) / 0.16)
        S["l_cmd_pos"] = P
        if te >= LID_T_OUT:
            _la_set("hold", t)
    elif st == "hold":
        S["l_cmd_pos"] = S["l_side0"] + e * LID_AWAY
        d_now = D["lid"][:2] - D["l_pos"][:2]          # where the lid sits in the hand
        S["lid_d"] = d_now if te <= 0.1 else 0.8 * S["lid_d"] + 0.2 * d_now
        go_back = fl["pour_done"] and (t - fl["exit_t0"]) >= LID_BACK_DELAY
        if S["open_time"] > 4.3 and S["pa"] not in ("enter", "pour", "cut"):
            go_back = True                            # safety net: never leave the dish open
        if go_back:
            S["l_back0"] = S["l_cmd_pos"].copy()
            S["back_s"] = 0.0
            S["back_end_t"] = None
            _la_set("back", t)
    elif st == "back":
        tgt_xy = D["dish"][:2] - S["lid_d"]            # the lid centred on the dish
        tgt = np.array([tgt_xy[0], tgt_xy[1], z_grasp + LID_LIFT])

        lead = _clip(0.9 * S["tau_est"], 0.05, 0.14)      # lead matched to this arm's measured lag

        def _at(sc):
            x = sc / LID_T_BACK
            prog = min(1.0, _mj(x) + lead * _dmj(x) / LID_T_BACK)         # led, never past the end
            Q = S["l_back0"] + (tgt - S["l_back0"]) * prog
            Q[2] = S["l_back0"][2] + (tgt[2] - S["l_back0"][2]) * _smooth(x)
            return Q

        # the clock of the move only runs while the lid hand may advance: it stays clear of
        # the pour hand (side by side) until that hand has left along the pour direction
        nxt = _at(S["back_s"] + dt)
        clear_x = D["p_xi_edge"] >= D["l_xi_max"] + 0.012
        if clear_x or float(np.dot(nxt - S["dish0"], e)) >= D["p_eta_max"] + 0.012 + HAND_HALF_Y:
            S["back_s"] += dt
        S["l_cmd_pos"] = _at(S["back_s"])
        if S["back_s"] >= LID_T_BACK and S["back_end_t"] is None:
            S["back_end_t"] = t
        there = float(np.linalg.norm(D["lid"][:2] - D["dish"][:2])) < 0.003
        if S["back_end_t"] is not None and (there or t - S["back_end_t"] > 0.5):
            S["l_hover"] = tgt.copy()
            S["align_ok"] = 0
            S["err_prev"] = None
            S["stuck_n"] = 0
            _la_set("align", t)
    elif st == "align":
        still = _lid_centring(D)
        S["l_cmd_pos"] = S["l_hover"].copy()
        err = float(np.linalg.norm(D["dish"][:2] - D["lid"][:2]))
        S["align_ok"] = S["align_ok"] + 1 if (err < 0.0007 and still < 0.00025) else 0
        if S["align_ok"] >= 2 or te > 0.6:
            S["stuck_n"] = 0
            S["lift_prev"] = D["lid_lift"]
            _la_set("lower", t)
    elif st == "lower":
        if D["lid_lift"] > 0.0075:                    # still above the rim of the base: keep centring
            _lid_centring(D)
        P = S["l_hover"].copy()
        P[2] = S["l_hover"][2] + (z_grasp - S["l_hover"][2]) * _smooth(te / 0.14)
        S["l_cmd_pos"] = P
        # the lid should be going down with the hand; if it stops well above its seat it is
        # sitting on the rim of the base: lift it again (still held), centre, lower again
        prev = S.get("lift_prev", D["lid_lift"])
        S["lift_prev"] = D["lid_lift"]
        stuck = te >= 0.16 and D["lid_lift"] > 0.003 and (D["lid_lift"] - prev) > -0.0002
        S["stuck_n"] = S.get("stuck_n", 0) + 1 if stuck else 0
        off = float(np.linalg.norm(D["dish"][:2] - D["lid"][:2]))
        if S["stuck_n"] >= 3 and off > 0.0009 and S.get("unstick_n", 0) < 2:
            S["unstick_n"] = S.get("unstick_n", 0) + 1
            S["l_re0"] = S["l_cmd_pos"].copy()
            S["l_hover"] = S["l_cmd_pos"].copy()
            S["l_hover"][2] = z_grasp + 0.010
            _la_set("relift", t)
        elif S["stuck_n"] >= 3 and off <= 0.0009:
            _la_set("release", t)                     # centred and as low as the hand takes it: let it drop
        elif (D["lid_lift"] < 0.0008 and te >= 0.12) or te >= 0.45:
            _la_set("release", t)
    elif st == "release":
        S["l_grip"] = 0.04
        if te >= 0.25 and (not D["seated"]) and S.get("reseat_n", 0) < 2:
            # the lid is not on its seat: take it again where it is, lift, centre, lower
            S["reseat_n"] = S.get("reseat_n", 0) + 1
            S["l_rg0"] = S["l_cmd_pos"].copy()
            tgt = S["l_cmd_pos"].copy()
            tgt[:2] += D["lid"][:2] - D["l_pos"][:2]
            tgt[2] = max(z_grasp, float(D["lid"][2]) + 0.6 * S["skirt"])
            S["l_rg1"] = tgt
            _la_set("regrasp", t)
        elif te >= 0.45:
            S["l_rise0"] = S["l_cmd_pos"].copy()
            _la_set("rise", t)
    elif st == "regrasp":
        S["l_cmd_pos"] = S["l_rg0"] + (S["l_rg1"] - S["l_rg0"]) * _smooth(te / 0.25)
        S["l_grip"] = 0.04 if te < 0.3 else grip_closed
        if te >= 0.75:
            S["l_re0"] = S["l_cmd_pos"].copy()
            S["l_hover"] = S["l_cmd_pos"].copy()
            S["l_hover"][2] = z_grasp + 0.010
            _la_set("relift", t)
    elif st == "relift":
        S["l_cmd_pos"] = S["l_re0"] + (S["l_hover"] - S["l_re0"]) * _smooth(te / 0.2)
        if te >= 0.24:
            S["align_ok"] = 0
            S["err_prev"] = None
            S["stuck_n"] = 0
            _la_set("align", t)
    elif st == "rise":
        S["l_grip"] = 0.04
        top = S["l_rise0"] + ZAX * 0.030
        S["l_cmd_pos"] = S["l_rise0"] + (top - S["l_rise0"]) * _smooth(te / 0.45)
        if te >= 0.5:
            S["l_ret0"] = top
            _la_set("retreat", t)
    elif st == "retreat":
        P1 = S["l_ret0"] + e * LID_PARK
        S["l_cmd_pos"] = S["l_ret0"] + (P1 - S["l_ret0"]) * _smooth(te / 1.0)
        if te >= 1.1:
            _la_set("done", t)


# ------------------------------------------------------------------ main
def _act(obs):
    if not S.get("init", False):
        if "brain" not in S:
            _defaults()
        _first(obs)
    D = _derive(obs)
    S["brain"].observe(D["th_f"], D["th_h"], D["flask_ml"], D["flow"])
    if not D["seated"]:
        S["open_time"] += S["dt"]          # our own clock of the time the dish has been open
    _pour_arm(D)
    _lid_arm(D)
    if S["pa"] == "done" and S["la"] == "done":
        return None
    return {"pour": {"pos": [float(c) for c in S["p_cmd_pos"]],
                     "quat": [float(c) for c in S["p_cmd_quat"]],
                     "grip": float(S["p_grip"])},
            "lid": {"pos": [float(c) for c in (S["l_cmd_pos"] + S["lid_trim"])],
                    "quat": [float(c) for c in S["l_quat"]],
                    "grip": float(S["l_grip"])}}


def act(obs):
    try:
        out = _act(obs)
    except Exception as exc:  # never crash the episode: hold the last command
        if not S.get("warned", False):
            S["warned"] = True
            print("policy error:", repr(exc))
        out = S.get("last_action", None)
        if out is None:
            a = obs["arms"]
            out = {"pour": {"pos": [float(c) for c in a["pour"]["tool_pos"]],
                            "quat": [float(c) for c in a["pour"]["tool_quat"]], "grip": 0.035},
                   "lid": {"pos": [float(c) for c in a["lid"]["tool_pos"]],
                           "quat": [float(c) for c in a["lid"]["tool_quat"]], "grip": 0.04}}
    if out is not None:
        S["last_action"] = out
    return out
