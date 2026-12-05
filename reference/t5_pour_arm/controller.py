"""Reference controller for t5_pour on an arm built of joint modules (reference/t5_pour_arm).

The robot is a four-axis arm: a pan joint on a column, then a shoulder, an elbow and a wrist whose
axes are level and parallel, with round links between them. The gripper sits on the wrist's output
flange, so the wrist axis runs through the neck of the flask it holds: pan, shoulder and elbow put
the neck where it should be, and the wrist alone sets how far the flask is tipped. A load cell
between the forearm and the wrist carries the wrist, the gripper and the flask.

Kinematics come from the design itself (info["robot"]): the axis of every joint and a point on it
at the zero configuration. Forward kinematics is the product of the four rotations; inverse
kinematics is damped least squares on (neck position, tip angle). Long moves are interpolated in
joint space, the short moves next to glass in a straight line, all far below the rated speeds.

The pour is closed-loop on weight, as in reference/t5_pour: tip until weight starts to leave,
hold a gentle stream, tip back when 20 g have gone. The same load cell tells when the flask
stands on the bench again: the last millimetres down are taken slowly and the hand opens once the
bench has taken a newton of the flask's weight.

Nothing here sees the flask or the dish. The controller goes to the nominal positions of the task
brief; the V jaws centre a neck that stands a few millimetres off.
"""

import math

import numpy as np

CHAIN = ("pan", "shoulder", "elbow", "wrist")
ELBOW_UP = (0.0, 0.7, -2.4, 0.0)  # a pose of the family the arm works in: upper arm up and out, forearm hanging
NECK_FROM_HAND = 0.045 + 0.05 - 0.0213  # jaw port + where the V of a 50 mm finger_vee is centred
GRIP_ABOVE_SHOULDER = 0.018  # where on the neck the jaws close, above the start of the neck
OPEN = 0.066
HOVER = 0.055  # the open hand comes over the flask this far above the grip height
CLEAR = 0.050  # lift before carrying and tipping
POUR_HEIGHT = 0.085  # height of the neck axis while pouring
TOUCH_FROM = 0.006  # the last millimetres down to the bench are taken slowly, feeling for it
LIP_AHEAD = 0.034  # the pouring lip leads the neck centre by about this much when tipped
READY, LIMIT = math.radians(84.0), math.radians(112.0)  # no flow at 84 degrees with this fill
TARGET_G, G = 20.0, 9.81
SWING = 1.0  # rad/s, fastest joint in a joint-space move
UP = np.array([0.0, 0.0, 1.0])


def rotation(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = 1.0 - c
    return np.array(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ]
    )


class Arm:
    """The chain pan, shoulder, elbow, wrist as the design describes it."""

    def __init__(self, robot):
        parts = {p["id"]: p for p in robot["parts"]}
        self.axis, self.point = [], []
        for name in CHAIN:
            joint = parts[name]["joints"][0]
            axis = np.array(joint["axis"], dtype=float)
            self.axis.append(axis / np.linalg.norm(axis))
            self.point.append(np.array(joint["through"], dtype=float))
        hand = parts["hand"]
        reach = np.array(hand["z_axis"], dtype=float)
        self.neck0 = np.array(hand["origin"], dtype=float) + NECK_FROM_HAND * reach  # centre of the V jaws
        self.flask0 = np.array(hand["x_axis"], dtype=float)  # the axis of a gripped flask, mouth end
        self.cell0 = np.array(parts["cell"]["z_axis"], dtype=float)  # the load cell's axis, towards the load
        out = np.cross(self.axis[1], UP)  # level, square to the shoulder axis: the way the arm reaches
        self.out0 = out / np.linalg.norm(out)

    def frame(self, q, joints=4):
        """Rotation and shift that carry a point of the zero configuration to where q puts it."""
        turn, shift = np.eye(3), np.zeros(3)
        for i in range(joints):
            step = rotation(self.axis[i], q[i])
            shift = turn @ (self.point[i] - step @ self.point[i]) + shift
            turn = turn @ step
        return turn, shift

    def out(self, q):
        return rotation(self.axis[0], q[0]) @ self.out0

    def pose(self, q):
        """Neck centre (x, y, z) and tip angle: 0 = flask upright, positive = mouth leaning outwards."""
        turn, shift = self.frame(q)
        neck = turn @ self.neck0 + shift
        flask = turn @ self.flask0
        return np.array([neck[0], neck[1], neck[2], math.atan2(float(flask @ self.out(q)), float(flask[2]))])

    def cell_up(self, q):
        """Vertical component of the load cell's axis: -1 when the load hangs straight below it."""
        return float((self.frame(q, 3)[0] @ self.cell0)[2])

    def solve(self, target, seed, rounds=40):
        """Joint angles that put the neck and the tip angle at ``target``, near ``seed`` (damped least squares)."""
        q = np.array(seed, dtype=float)
        weight = np.array([1.0, 1.0, 1.0, 0.1])  # a radian of tip counts like 0.1 m
        for _ in range(rounds):
            miss = np.asarray(target, dtype=float) - self.pose(q)
            miss[3] = (miss[3] + math.pi) % (2.0 * math.pi) - math.pi
            miss *= weight
            if float(np.linalg.norm(miss)) < 1e-8:
                break
            jacobian = np.zeros((4, 4))
            here = self.pose(q)
            for i in range(4):
                nudged = q.copy()
                nudged[i] += 1e-6
                change = self.pose(nudged) - here
                change[3] = (change[3] + math.pi) % (2.0 * math.pi) - math.pi
                jacobian[:, i] = change * weight / 1e-6
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-8 * np.eye(4), miss)
            longest = float(np.max(np.abs(step)))
            q += step * min(1.0, 0.4 / longest) if longest > 0 else 0.0
        return q


def setup(info):
    global S, ARM
    task = info["task"]
    ARM = Arm(info["robot"])
    flask = np.array(task["objects_nominal"]["flask"][:2])
    dish = np.array(task["objects_nominal"]["dish_base_00"][:2])
    neck_radius = task["labware"]["flask"]["neck_radius"]
    grip_z = task["labware"]["flask"]["neck_starts_at_z"] + GRIP_ABOVE_SHOULDER

    def reach(xy, z, tip=0.0, seed=None):
        if seed is None:
            away = xy - ARM.point[0][:2]
            seed = np.array(ELBOW_UP)
            seed[0] = math.atan2(away[1], away[0]) - math.atan2(ARM.out0[1], ARM.out0[0])
        return ARM.solve([xy[0], xy[1], z, tip], seed)

    q_grip = reach(flask, grip_z)
    # The flask is tipped outwards, along the way the arm reaches, so the neck stops short of the dish centre by
    # the lead of the lip; where "outwards" points depends on the pose, hence the few rounds.
    q_pour = reach(dish, grip_z + CLEAR)
    for _ in range(6):
        q_pour = reach(dish - LIP_AHEAD * ARM.out(q_pour)[:2], grip_z + CLEAR, 0.0, q_pour)
    pour_xy = ARM.pose(q_pour)[:2]
    S = {
        "state": "start",
        "since": 0.0,
        "q": None,  # the joint angles commanded now
        "move": None,
        "gap": OPEN,
        "closed": 2.0 * (1.155 * neck_radius - 0.010) - 0.002,  # the V jaws meet the neck 2 mm before this: full grip force
        "q_home": None,
        "q_hover": reach(flask, grip_z + HOVER, 0.0, q_grip),
        "q_lift": reach(flask, grip_z + CLEAR, 0.0, q_grip),
        "q_over_dish": q_pour,
        "grip": np.array([flask[0], flask[1], grip_z, 0.0]),
        "hover": np.array([flask[0], flask[1], grip_z + HOVER, 0.0]),
        "lift": np.array([flask[0], flask[1], grip_z + CLEAR, 0.0]),
        "tipped": np.array([pour_xy[0], pour_xy[1], grip_z + CLEAR, READY]),
        "pouring": np.array([pour_xy[0], pour_xy[1], POUR_HEIGHT, READY]),
        "over_dish": np.array([pour_xy[0], pour_xy[1], grip_z + CLEAR, 0.0]),
        "tilt": READY,
        "q_ready": None,
        "plumb": -1.0,
        "slow": None,
        "tare": None,
        "history": [],
        "rate": 0.0,
        "carried": None,
        "log": [],
    }


def joint_move(goal, t, speed=SWING):
    """Start a move interpolated in joint space; the fastest joint peaks at ``speed``."""
    start = S["q"].copy()
    S["move"] = {"line": False, "from": start, "to": np.array(goal, dtype=float), "t0": t, "T": max(0.3, 1.5 * float(np.max(np.abs(goal - start))) / speed)}


def line_move(goal, t, speed=0.06, tip_speed=math.radians(30.0)):
    """Start a move along a straight line of (neck position, tip angle), peaking at ``speed`` m/s and ``tip_speed`` rad/s."""
    start = ARM.pose(S["q"])
    goal = np.array(goal, dtype=float)
    span = max(float(np.linalg.norm(goal[:3] - start[:3])) / speed, abs(goal[3] - start[3]) / tip_speed)
    S["move"] = {"line": True, "from": start, "to": goal, "t0": t, "T": max(0.3, 1.5 * span)}


def advance(t):
    """Follow the move in hand with a smooth start and stop; True once it has arrived."""
    move = S["move"]
    x = min(1.0, (t - move["t0"]) / move["T"])
    s = x * x * (3.0 - 2.0 * x)
    target = move["from"] + s * (move["to"] - move["from"])
    S["q"] = ARM.solve(target, S["q"], 6) if move["line"] else target
    return x >= 1.0


def step(obs):
    t = obs["t"]
    if S["q"] is None:
        S["q"] = np.array([obs["joints"][name] for name in CHAIN], dtype=float)
        S["q_home"] = S["q"].copy()
    # The cell reads the pull along its own axis; over the cosine of its lean that is the weight hanging on it.
    weight = -obs["sensors"]["cell"] / S["plumb"]
    S["slow"] = weight if S["slow"] is None else S["slow"] + 0.04 * (weight - S["slow"])  # ~0.5 s filter
    state, done = S["state"], False

    def go(new, begin=None, *args, **kwargs):
        S["state"], S["since"] = new, t
        S["log"].append((round(t, 2), new))
        if begin is not None:
            begin(*args, t, **kwargs)

    if state == "start":
        go("reach", joint_move, S["q_hover"])
    elif state == "reach":
        if advance(t):
            go("descend", line_move, S["grip"])
    elif state == "descend":
        if advance(t) and t - S["since"] > S["move"]["T"] + 0.2:
            S["gap"] = S["closed"]
            go("grip")
    elif state == "grip":
        if t - S["since"] > 1.0:
            go("raise", line_move, S["lift"])
    elif state == "raise":
        if advance(t):
            go("carry", joint_move, S["q_over_dish"])
    elif state == "carry":
        if advance(t):
            go("tip", line_move, S["tipped"])
    elif state == "tip":
        if advance(t):
            go("lower", line_move, S["pouring"])
    elif state == "lower":
        if advance(t) and t - S["since"] > S["move"]["T"] + 0.5:
            S["q_ready"] = S["q"].copy()
            S["plumb"] = ARM.cell_up(S["q"])
            go("tare")
    elif state == "tare":
        if t - S["since"] < 1.0:
            S["slow"] = weight  # let the arm settle, then average afresh
        if t - S["since"] > 3.5:
            S["tare"] = S["slow"]
            S["history"] = []
            go("pour")
    elif state == "pour":
        S["history"].append(S["slow"])
        if len(S["history"]) > 25:
            S["rate"] = (S["history"][-26] - S["history"][-1]) / G * 1000.0 / 0.5  # g/s over the last half second
        rate = max(S["rate"], 0.0)
        # The slow filter lags the true weight by about half a second of flow; add that back.
        poured = (S["tare"] - S["slow"]) / G * 1000.0 + 0.5 * rate
        # Tip slowly until weight starts to fall, then only as needed to keep a stream of about 3 g/s.
        # Stop early by what will still leave the flask while it tips back (about a tenth of a second of flow).
        if poured >= TARGET_G - 0.1 * rate or S["tilt"] >= LIMIT:
            S["log"].append((round(t, 2), "poured %.2f g at %.2f g/s, tip %.2f deg" % (poured, rate, math.degrees(S["tilt"]))))
            go("stop")
        elif poured < 2.0:
            S["tilt"] = min(LIMIT, S["tilt"] + math.radians(1.0) * 0.02)
        elif rate < 3.0:
            S["tilt"] = min(LIMIT, S["tilt"] + math.radians(0.4) * 0.02)
    elif state == "stop":
        S["tilt"] = max(READY, S["tilt"] - math.radians(120.0) * 0.02)
        if S["tilt"] <= READY and t - S["since"] > 1.0:
            go("up", line_move, S["tipped"])
    elif state == "up":
        if advance(t):
            go("level", line_move, S["over_dish"], tip_speed=math.radians(40.0))
    elif state == "level":
        if advance(t):
            go("back", joint_move, S["q_lift"])
    elif state == "back":
        if advance(t):
            go("down", line_move, S["grip"] + np.array([0.0, 0.0, TOUCH_FROM, 0.0]))
    elif state == "down":
        if advance(t) and t - S["since"] > S["move"]["T"] + 0.6:
            S["plumb"] = ARM.cell_up(S["q"])
            S["carried"] = None
            go("touch", line_move, S["grip"] - np.array([0.0, 0.0, 0.0015, 0.0]), speed=0.010)
    elif state == "touch":
        if S["carried"] is None:
            S["carried"] = weight
        # Stop as soon as the bench takes a newton of the flask's weight, or just below the height it was picked up at.
        landed = S["carried"] - weight > 1.0
        if landed or advance(t):
            S["log"].append((round(t, 2), "the bench took the flask" if landed else "stopped at the pick-up height"))
            S["gap"] = OPEN
            go("release")
    elif state == "release":
        if t - S["since"] > 0.8:
            go("retreat", line_move, S["hover"])
    elif state == "retreat":
        if advance(t):
            go("home", joint_move, S["q_home"])
    elif state == "home":
        done = advance(t) and t - S["since"] > S["move"]["T"] + 0.3
    q = S["q"]
    if state in ("pour", "stop"):
        q = S["q_ready"].copy()
        q[3] += S["tilt"] - READY if ARM.axis[3] @ ARM.axis[1] > 0 else READY - S["tilt"]
        S["q"] = q
    commands = {name: float(q[i]) for i, name in enumerate(CHAIN)}
    commands["hand"] = S["gap"]
    commands["done"] = done
    return commands
