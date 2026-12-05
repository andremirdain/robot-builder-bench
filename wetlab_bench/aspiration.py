"""Score a seeded, two-arm media aspiration episode. All geometry is in metres."""
from __future__ import annotations

import math
import random

from wetlab_bench.aspiration_scene import AspirationScene, DISH_RADIUS, TIP_RADIUS, WALL_HEIGHT
from wetlab_bench.episode import drive_policy

DT = 0.02
MAX_RESIDUAL_ML = 1.5
MAX_SPILL_ML = 0.15
EDGE_START_M = 0.037
DRAG_LIMIT_M = 0.0025
FLOW_ML_S = 3.0
RULES = {
    "handling": "Park the lid, pick up the pipette, and hold the dish during aspiration.",
    "floor": "Allow a stationary low-edge touch; protect the interior and avoid dragging.",
    "tool_contact": "Keep the working tip clear of unintended surfaces.",
    "spill": "Keep spilled media below the spill tolerance.",
    "transfer": "Collect the target amount of media in waste.",
    "finish": "Withdraw the tip, switch off suction, and return the dish to its support.",
}
EXPECTED = {"pass": set(), "scrape": {"floor"}, "spill": {"spill", "transfer"}, "tip_contact": {"tool_contact"}}


def volume_below(height, angle):
    """mL below a horizontal plane in a tilted circular dish, before overflow.

    Height is world vertical displacement from the floor centre. Integrating
    local depth against circular chords exactly handles the dry high side.
    """
    r = DISH_RADIUS
    sine, cosine = abs(math.sin(angle)), math.cos(angle)
    if sine < 1e-10:
        return max(0., height) * math.pi * r*r * 1e6
    cut = -height / sine
    if cut >= r:
        return 0.
    if cut <= -r:
        return height * math.pi * r*r / cosine * 1e6
    chord = math.sqrt(max(0., r*r - cut*cut))
    area = r*r * math.acos(cut/r) - cut*chord
    moment = (2./3.) * chord**3
    return max(0., (height * area + sine * moment) / cosine * 1e6)


class Media:
    def __init__(self, seed):
        self.initial = random.Random(seed + 372).uniform(12., 14.)
        self.remaining = self.initial
        self.spilled = self.waste = 0.
        self.spill_xy = None

    def step(self, obs, dt):
        angle = math.radians(obs["dish_tilt_deg"])
        low_rim = WALL_HEIGHT * math.cos(angle) - DISH_RADIUS * abs(math.sin(angle))
        overflow = max(0., self.remaining - volume_below(low_rim, angle))
        if overflow > 1e-9 and self.spill_xy is None:
            sign = 1 if angle >= 0 else -1
            self.spill_xy = (obs["dish_pos"][0] + sign * DISH_RADIUS * math.cos(angle)
                             + WALL_HEIGHT * math.sin(angle), obs["dish_pos"][1])
        self.remaining -= overflow
        self.spilled += overflow
        x, y, z = obs["tip_local"]
        if (obs["suction"] and obs["right_held"] == "pipette"
                and math.hypot(x, y) < DISH_RADIUS and -TIP_RADIUS <= z <= WALL_HEIGHT):
            inlet_height = obs["tip_pos"][2] - obs["dish_pos"][2]
            available = max(0., self.remaining - volume_below(inlet_height, angle))
            flow = min(FLOW_ML_S * dt, available)
            self.remaining -= flow
            self.waste += flow

    def read(self, obs, surface=False):
        result = {"initial_ml": self.initial, "remaining_ml": self.remaining,
                  "waste_ml": self.waste, "spilled_ml": self.spilled}
        if surface:
            angle = math.radians(obs["dish_tilt_deg"])
            low = -DISH_RADIUS * abs(math.sin(angle))
            high = low + WALL_HEIGHT * math.cos(angle)
            for _ in range(25):
                mid = (low + high) / 2
                if volume_below(mid, angle) < self.remaining:
                    low = mid
                else:
                    high = mid
            result["surface_height_m"] = obs["dish_pos"][2] + (low + high)/2
        return result


class AspirationCell:
    def __init__(self, seed):
        self.scene = AspirationScene(seed)
        self.media = Media(seed)
        self.events = {}
        self.had_tool = self.held_dish = self.parked = self.lifted_level = False
        self.previous_contact = None
        self.contact_travel = self.max_drag = 0.
        self.path = []
        self.obs = self.start()

    @property
    def time(self):
        return self.scene.time

    def start(self):
        obs = self.scene.observe()
        obs["liquid"] = self.media.read(obs)
        return obs

    def fail(self, rule, detail):
        if rule not in self.events:
            self.events[rule] = {"rule": rule, "t": round(self.time, 3), "detail": detail}

    def monitor(self, obs):
        self.parked |= obs["lid_parked"]
        if obs["right_held"] == "pipette":
            self.had_tool = True
            if not self.parked:
                self.fail("handling", "Pipette taken before the lid was parked")
        if obs["left_held"] == "dish":
            self.held_dish = True
            if not self.had_tool:
                self.fail("handling", "Dish picked up before the pipette")
            height = obs["dish_pos"][2] - obs["dish_home"][2]
            if height >= 0.010 and abs(obs["dish_tilt_deg"]) <= 1.0:
                self.lifted_level = True
            if abs(obs["dish_tilt_deg"]) > 2.0 and not self.lifted_level:
                self.fail("handling", "Dish tilted before being lifted level")
            if obs["dish_pos"][2] - DISH_RADIUS * abs(math.sin(math.radians(obs["dish_tilt_deg"]))) < 0.002:
                self.fail("handling", "Dish crossed the work surface")
        if obs["dropped"] or (obs["suction"] and
                (obs["left_held"] != "dish" or obs["right_held"] != "pipette" or not obs["lid_parked"])):
            self.fail("handling", "Labware dropped or suction used without both objects secured")
        x, y, z = obs["tip_local"]
        sign = 1 if obs["dish_tilt_deg"] >= 0 else -1
        edge = sign*x >= EDGE_START_M and math.hypot(x, y) <= DISH_RADIUS + TIP_RADIUS
        touched = set(obs["tip_contacts"])
        if "floor" in touched:
            if self.previous_contact is not None:
                self.contact_travel += math.dist((x,y), self.previous_contact)
            self.previous_contact = (x,y)
            self.max_drag = max(self.max_drag, self.contact_travel)
            if not self.path or math.dist((x,y), self.path[-1]) > 0.0002:
                self.path.append((x,y))
            if not edge:
                self.fail("floor", "Tip contacted the protected dish floor")
            if self.contact_travel >= DRAG_LIMIT_M:
                self.fail("floor", f"Tip slid {1000*self.contact_travel:.1f} mm against the dish floor")
        else:
            self.previous_contact = None
            self.contact_travel = 0.
        foreign = touched - {"wall", "floor"}
        if "wall" in touched and not edge:
            foreign.add("wall outside low edge")
        if foreign:
            self.fail("tool_contact", "Working tip touched " + ", ".join(sorted(foreign)))
        if self.media.spilled > MAX_SPILL_ML:
            self.fail("spill", "Media crossed the rim onto the work surface")

    def step(self, action):
        # Resolve brief contact and measure relative motion between control ticks.
        for _ in range(4):
            obs = self.scene.step(action, DT/4)
            self.media.step(obs, DT/4)
            self.monitor(obs)
        obs["liquid"] = self.media.read(obs)
        self.obs = obs
        return obs

    def unstable(self):
        return False

    def report(self, ended, error):
        o = self.scene.observe()
        if not (self.parked and self.had_tool and self.held_dish and self.lifted_level):
            self.fail("handling", "Required lid, dish, or pipette grasp was missed")
        if self.media.waste < self.media.initial - MAX_RESIDUAL_ML:
            self.fail("transfer", f"Only {self.media.waste:.2f} mL reached waste")
        x,y,z = o["tip_local"]
        if (ended != "policy_finished" or o["suction"] or not o["dish_supported"]
                or (math.hypot(x,y) < DISH_RADIUS + TIP_RADIUS and z < WALL_HEIGHT + TIP_RADIUS)):
            self.fail("finish", error or "Dish, tool, or suction did not reach its required final state")
        rules = [{"rule": key, "text": desc, "ok": key not in self.events,
                  "t": self.events.get(key, {}).get("t"), "detail": self.events.get(key, {}).get("detail","")}
                 for key, desc in RULES.items()]
        return {"passed": not self.events, "broken": list(self.events), "rules": rules,
                "failures": list(self.events.values()), "rules_kept": len(rules)-len(self.events),
                "measured": {**self.media.read(o), "max_scrape_mm": round(1000*self.max_drag, 3)},
                "ended": ended, "error": error, "duration_s": round(self.time,2)}


def clean(action):
    if action is None or (isinstance(action, dict) and action.get("done") is True):
        return None
    if not isinstance(action, dict) or set(action) - {"left", "right", "suction"}:
        raise ValueError("Use left/right hand commands and a boolean suction command")
    if not isinstance(action.get("suction", False), bool):
        raise ValueError("suction must be boolean")
    for arm in ("left","right"):
        cmd = action.get(arm, {})
        keys = {"pos","grip","tilt_deg"} if arm == "left" else {"pos","grip"}
        if not isinstance(cmd,dict) or set(cmd)-keys or not isinstance(cmd.get("grip", False),bool):
            raise ValueError(f"Invalid {arm} hand command")
        if "pos" in cmd and (len(cmd["pos"]) != 3 or not all(math.isfinite(x) for x in cmd["pos"])):
            raise ValueError(f"{arm}.pos must contain three finite coordinates")
        if "tilt_deg" in cmd and not math.isfinite(cmd["tilt_deg"]):
            raise ValueError("tilt_deg must be finite")
    return action


class Capture:
    def __init__(self):
        self.frames = []

    def capture(self, cell, policy):
        if cell.time + 1e-7 < len(self.frames)/20:
            return
        obs = cell.obs
        liquid = cell.media.read(obs, surface=True)
        self.frames.append({"t":cell.time, "obs":obs, "liquid":liquid,
                            "phase":getattr(policy,"phase","Policy control"),
                            "failures":list(cell.events.values()), "contact_path":list(cell.path),
                            "primitives":cell.scene.primitives(media_ml=liquid["remaining_ml"],
                                          waste_ml=liquid["waste_ml"], spilled_ml=liquid["spilled_ml"],
                                          spill_pos=cell.media.spill_xy, surface_z=liquid["surface_height_m"])})


def run(policy, seed=0, recorder=None, variant="external"):
    cell = AspirationCell(seed)
    info = {"task":"aspiration", "control_dt_s":DT, "time_limit_s":40., "rules":RULES.copy(),
            "dish_radius_m":DISH_RADIUS, "wall_height_m":WALL_HEIGHT,
            "residual_allowance_ml":MAX_RESIDUAL_ML, "spill_allowance_ml":MAX_SPILL_ML,
            "edge_start_m":EDGE_START_M, "drag_limit_m":DRAG_LIMIT_M}
    if recorder:
        recorder.capture(cell, policy)
    ended,error = drive_policy(policy,cell,describe=lambda:info,clean=clean,time_limit_s=40.,
                               dt=DT,recorder=recorder)
    return {**cell.report(ended,error),"seed":seed,"variant":variant,
            "simulator":"Kinematic aspiration workcell; geometric contacts and hydrostatic media"}
