"""Reference controller for t3_lid: a suction cup on a vertical stage.

Lower the cup until its vacuum switch reports a seal, lift the lid, hold it, put it back, let go.
The only feedback used is the stage encoder and the cup's vacuum switch.
"""

CUP_REACH = 0.033  # cup face below its mount
LIFT = 0.065  # how far the lid is raised
HOLD_S = 3.6


def setup(info):
    global touch, state, since, sealed_at
    parts = {part["id"]: part for part in info["robot"]["parts"]}
    labware = info["task"]["labware"]
    lid_top = labware["dish_lid"]["sits_at_z_above_base_origin"] + labware["dish_lid"]["height"]
    # Stage position at which the cup face meets the lid top (the cup origin is given at stage position 0).
    touch = lid_top - (parts["cup"]["origin"][2] - CUP_REACH)
    state, since, sealed_at = "approach", 0.0, touch


def step(obs):
    global state, since, sealed_at
    t, at, sealed = obs["t"], obs["joints"]["lift"], obs["joints"]["cup"] > 0.5

    def go(new):
        global state, since
        state, since = new, t

    if state == "approach":
        # Come down to 3 mm above the lid quickly, then creep until the cup seals.
        target = touch + 0.003 if at > touch + 0.004 else max(at - 0.0006, touch - 0.001)
        if sealed:
            sealed_at = at
            go("lift")
        return {"lift": target, "cup": 1}
    if state == "lift":
        if at > sealed_at + LIFT - 0.002:
            go("hold")
        return {"lift": sealed_at + LIFT, "cup": 1}
    if state == "hold":
        if t - since > HOLD_S:
            go("lower")
        return {"lift": sealed_at + LIFT, "cup": 1}
    if state == "lower":
        # Stop a fraction of a millimetre above where the lid was picked up, so it is not pressed down.
        if at < sealed_at + 0.0006:
            go("settle")
        return {"lift": sealed_at + 0.0003, "cup": 1}
    if state == "settle":
        if t - since > 0.3:
            go("release")
        return {"lift": sealed_at + 0.0003, "cup": 1}
    if state == "release":
        if t - since > 0.3:
            go("retreat")
        return {"lift": sealed_at + 0.0003, "cup": 0}
    return {"lift": sealed_at + 0.04, "cup": 0, "done": t - since > 1.5}
