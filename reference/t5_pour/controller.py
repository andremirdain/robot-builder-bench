"""Reference controller for t5_pour.

The robot is a two-axis gantry (travel along the line from the flask to the dish, and lift) with a
wrist that turns about the horizontal axis through the flask's neck, a V-jaw gripper on the wrist,
and a load cell between the lift and the wrist. It starts with its open jaws around the neck.

The pour is closed-loop on weight: the load cell carries the wrist, the gripper and the flask, so
whatever leaves the flask shows up as lost weight. The controller tips until weight starts to
fall, holds a gentle stream, and tips back when 20 g have gone.
"""

import math

GRIP_ABOVE_SHOULDER = 0.018  # where on the neck the jaws close, above the start of the neck
NECK_FROM_HAND = 0.045 + 0.05 - 0.0213  # jaw port + where the V of a 50 mm finger_vee is centred
OPEN = 0.060
CLEAR = 0.035  # lift before tipping, so that the base swings clear of the bench
POUR_HEIGHT = 0.085  # height of the neck axis while pouring
LIP_AHEAD = 0.034  # the pouring lip leads the neck centre by about this much when tipped
READY, LIMIT = math.radians(84.0), math.radians(112.0)  # no flow at 84 degrees with this fill
TARGET_G, G = 20.0, 9.81


def setup(info):
    global S
    task = info["task"]
    parts = {p["id"]: p for p in info["robot"]["parts"]}
    travel_axis = parts["travel"]["joints"][0]["axis"]
    hand = parts["hand"]
    neck0 = [hand["origin"][i] + NECK_FROM_HAND * hand["z_axis"][i] for i in range(3)]  # at travel = lift = 0
    flask = task["objects_nominal"]["flask"]
    dish = task["objects_nominal"]["dish_base_00"]

    def along(point):
        return (point[0] - neck0[0]) * travel_axis[0] + (point[1] - neck0[1]) * travel_axis[1]

    grip_z = task["labware"]["flask"]["neck_starts_at_z"] + GRIP_ABOVE_SHOULDER
    neck_radius = task["labware"]["flask"]["neck_radius"]
    S = {
        "state": "grip",
        "closed": 2.0 * (1.155 * neck_radius - 0.010) - 0.002,  # the V jaws meet the neck 2 mm before this: full grip force
        "slow": None,
        "history": [],
        "since": 0.0,
        "q_flask": along(flask),
        "q_pour": along(dish) - LIP_AHEAD,
        "z_grip": grip_z - neck0[2],
        "z_pour": POUR_HEIGHT - neck0[2],
        "travel": None,
        "lift": None,
        "wrist": 0.0,
        "weight": None,
        "tare": None,
        "last": None,
        "rate": 0.0,
    }


def approach(key, target, speed, dt=0.02):
    """Move a commanded value towards its target at a limited speed; report arrival."""
    step = speed * dt
    S[key] += max(-step, min(step, target - S[key]))
    return abs(S[key] - target) < 1e-9


def step(obs):
    t = obs["t"]
    if S["travel"] is None:
        S["travel"], S["lift"] = obs["joints"]["travel"], obs["joints"]["lift"]
    reading = obs["sensors"]["cell"]
    S["weight"] = reading if S["weight"] is None else S["weight"] + 0.2 * (reading - S["weight"])  # ~0.1 s filter
    S["slow"] = reading if S["slow"] is None else S["slow"] + 0.04 * (reading - S["slow"])  # ~0.5 s filter
    state, gap, done = S["state"], S["closed"], False

    def go(new):
        S["state"], S["since"] = new, t

    if state == "grip":
        if t - S["since"] > 1.0:
            go("raise")
    elif state == "raise":
        if approach("lift", S["z_grip"] + CLEAR, 0.05):
            go("carry")
    elif state == "carry":
        if approach("travel", S["q_pour"], 0.08):
            go("tip")
    elif state == "tip":
        if approach("wrist", -READY, math.radians(30.0)):
            go("lower")
    elif state == "lower":
        if approach("lift", S["z_pour"], 0.05) and t - S["since"] > 0.5:
            go("tare")
    elif state == "tare":
        if t - S["since"] < 1.0:
            S["slow"] = reading  # let the lift settle, then average afresh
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
        if poured >= TARGET_G - 0.1 * rate or S["wrist"] <= -LIMIT:
            go("stop")
        elif poured < 2.0:
            approach("wrist", -LIMIT, math.radians(1.0))
        elif rate < 3.0:
            approach("wrist", -LIMIT, math.radians(0.4))
    elif state == "stop":
        if approach("wrist", -READY, math.radians(120.0)) and t - S["since"] > 1.0:
            go("up")
    elif state == "up":
        if approach("lift", S["z_grip"] + CLEAR, 0.05):
            go("level")
    elif state == "level":
        if approach("wrist", 0.0, math.radians(40.0)):
            go("back")
    elif state == "back":
        if approach("travel", S["q_flask"], 0.08):
            go("down")
    elif state == "down":
        if approach("lift", S["z_grip"] + 0.0005, 0.03) and t - S["since"] > 0.5:
            go("release")
    elif state == "release":
        gap = OPEN
        done = t - S["since"] > 1.5
    return {"travel": S["travel"], "lift": S["lift"], "wrist": S["wrist"], "hand": gap if state != "grip" or t > 0.2 else OPEN, "done": done}
