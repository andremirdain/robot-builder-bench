"""Reference controller for t1_reach: analytic inverse kinematics of a pan + two-link arm."""

import math

L1, L2 = 0.362, 0.335  # shoulder axis to elbow axis, elbow axis to the tip of the forearm
SECONDS_PER_TARGET = 8.0


def setup(info):
    global targets, shoulder_origin
    targets = info["task"]["targets"]
    joints = {part["id"]: part for part in info["robot"]["parts"]}
    shoulder_origin = joints["shoulder"]["joints"][0]["through"]


def solve(point):
    dx, dy = point[0] - shoulder_origin[0], point[1] - 0.0
    pan = math.atan2(dy, dx)
    r, z = math.hypot(dx, dy), point[2] - shoulder_origin[2]
    reach = min(math.hypot(r, z), L1 + L2 - 1e-3)
    elbow = math.acos(max(-1.0, min(1.0, (reach**2 - L1**2 - L2**2) / (2 * L1 * L2))))
    shoulder = math.atan2(r, z) - math.atan2(L2 * math.sin(elbow), L1 + L2 * math.cos(elbow))
    return pan, shoulder, elbow


def step(obs):
    index = min(int(obs["t"] // SECONDS_PER_TARGET), len(targets) - 1)
    pan, shoulder, elbow = solve(targets[index])
    return {"pan": pan, "shoulder": shoulder, "elbow": elbow, "done": obs["t"] > SECONDS_PER_TARGET * len(targets)}
