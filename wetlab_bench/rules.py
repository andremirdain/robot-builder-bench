"""The rules of pouring an agar plate, as checks on the simulated bench.

Every number lives in ``RuleSpec``. A rule is either watched all through the episode (it fails at
a moment, which is recorded) or judged on the finished plate. ``RuleMonitor.report()`` lists every
rule with pass or fail, when it failed and by how much.

Change a number here and the benchmark changes with it; nothing else hard-codes them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RULES = (
    # id, when it is judged, what it says
    ("open_time", "during", "The dish is open (lid off its base) for no longer than {max_open_s:g} s in total."),
    ("dish_near_flame", "during", "While the dish is open it stays within {flame_radius_cm:g} cm of the flame."),
    ("pour_near_flame", "during", "Agar leaves the flask within {flame_radius_cm:g} cm of the flame."),
    ("lid_never_down", "during", "The lid is never put down: off the dish, it touches nothing but the gripper."),
    ("lid_faces_down", "during", "The inside of the lid keeps facing down (tilt under {lid_max_tilt_deg:g} degrees)."),
    ("no_touch", "during", "The flask never touches the dish or its lid."),
    ("intact", "during", "Nothing is broken: no knock over {break_force_n:g} N on the flask, no more than {crush_force_n:g} N from a gripper on the dish or its lid, squeezing or pressing."),
    ("no_collision", "during", "The arms hit nothing: not the bench, the lamp or each other, and they touch labware with their fingertips only (contact over {collision_force_n:g} N)."),
    ("fill", "end", "The dish holds {fill_low_ml:g} to {fill_high_ml:g} mL (target {target_ml:g} mL)."),
    ("coverage", "end", "Agar covers at least {min_coverage_pct:g}% of the dish floor."),
    ("spill", "end", "No more than {max_spill_ml:g} mL is spilled."),
    ("pour_temperature", "end", "The agar was poured between {temp_low_c:g} and {temp_high_c:g} C."),
    ("closed", "end", "The plate ends closed: lid seated, dish upright and at rest, gripper off."),
    ("flask_returned", "end", "The flask ends upright on the bench, released."),
)


LABELS = {
    "open_time": "dish open {max_open_s:g} s at most",
    "dish_near_flame": "open dish within {flame_radius_cm:g} cm of flame",
    "pour_near_flame": "pour within {flame_radius_cm:g} cm of flame",
    "lid_never_down": "lid never put down",
    "lid_faces_down": "lid inside faces down",
    "no_touch": "flask never touches dish",
    "intact": "nothing broken",
    "no_collision": "arms hit nothing",
    "fill": "{fill_low_ml:g} to {fill_high_ml:g} mL in the dish",
    "coverage": "agar covers the floor",
    "spill": "under {max_spill_ml:g} mL spilled",
    "pour_temperature": "poured at {temp_low_c:g} to {temp_high_c:g} C",
    "closed": "plate ends closed, at rest",
    "flask_returned": "flask back on the bench",
}


@dataclass(frozen=True)
class RuleSpec:
    max_open_s: float = 5.0  # [Owen] "don't keep items open more than 5 seconds"
    flame_radius_m: float = 0.10  # [Owen] "be within 10 cm of the open flame"
    lid_max_tilt_deg: float = 45.0  # [assumed]
    target_ml: float = 20.0  # [lit] common for a 100 mm plate
    fill_window_ml: tuple = (15.0, 25.0)  # [assumed]
    min_coverage: float = 0.97  # [assumed]
    max_spill_ml: float = 3.0  # [assumed]
    pour_temperature_c: tuple = (45.0, 60.0)  # [lit]
    break_force_n: float = 150.0  # [assumed] borosilicate flask
    crush_force_n: float = 15.0  # [assumed] polystyrene dish or lid
    collision_force_n: float = 2.0  # [assumed] an arm pressing on the bench, the lamp or the other arm harder than this has hit it
    touch_force_n: float = 0.05  # a contact lighter than this is not counted as a touch

    def texts(self) -> dict:
        values = {
            "max_open_s": self.max_open_s,
            "flame_radius_cm": self.flame_radius_m * 100,
            "lid_max_tilt_deg": self.lid_max_tilt_deg,
            "break_force_n": self.break_force_n,
            "crush_force_n": self.crush_force_n,
            "collision_force_n": self.collision_force_n,
            "fill_low_ml": self.fill_window_ml[0],
            "fill_high_ml": self.fill_window_ml[1],
            "target_ml": self.target_ml,
            "min_coverage_pct": self.min_coverage * 100,
            "max_spill_ml": self.max_spill_ml,
            "temp_low_c": self.pour_temperature_c[0],
            "temp_high_c": self.pour_temperature_c[1],
        }
        return {rule: text.format(**values) for rule, _, text in RULES}

    def labels(self) -> dict:
        """Short names for a checklist, same keys as ``texts``."""
        low, high = self.fill_window_ml
        values = {"max_open_s": self.max_open_s, "flame_radius_cm": self.flame_radius_m * 100, "fill_low_ml": low, "fill_high_ml": high, "max_spill_ml": self.max_spill_ml, "temp_low_c": self.pour_temperature_c[0], "temp_high_c": self.pour_temperature_c[1]}
        return {rule: LABELS[rule].format(**values) for rule, _, _ in RULES}


class RuleMonitor:
    def __init__(self, spec: RuleSpec, cell):
        self.spec, self.cell = spec, cell
        self.violations: dict = {}  # rule id -> {"t", "detail"}
        self.open_s = 0.0
        self.is_open = False
        self.max_dish_flame_m = 0.0
        self.max_pour_flame_m = 0.0
        self.max_lid_tilt_deg = 0.0
        self.max_force = {"flask": 0.0, "dish": 0.0, "collision": 0.0}

    def begin(self) -> None:
        pass

    def _fail(self, rule: str, detail: str) -> None:
        if rule not in self.violations:
            self.violations[rule] = {"t": round(self.cell.time, 2), "detail": detail}

    def update(self) -> None:
        """Called once per control step, after physics and the liquid model."""
        from wetlab_bench.workcell import CONTROL_DT

        cell, spec = self.cell, self.spec
        flame = np.asarray(cell.flame_xy)
        self.is_open = not cell.lid_seated
        if self.is_open:
            self.open_s += CONTROL_DT
            if self.open_s > spec.max_open_s + 1e-9:
                self._fail("open_time", f"the dish had been open for {spec.max_open_s:g} s and the lid was still off")
            distance = float(np.linalg.norm(cell.pos(cell.base_body)[:2] - flame))
            self.max_dish_flame_m = max(self.max_dish_flame_m, distance)
            if distance > spec.flame_radius_m:
                self._fail("dish_near_flame", f"the dish was opened {distance * 100:.0f} cm from the flame")
            tilt = cell.tilt_deg(cell.lid_body)
            self.max_lid_tilt_deg = max(self.max_lid_tilt_deg, tilt)
            if tilt > spec.lid_max_tilt_deg:
                self._fail("lid_faces_down", f"the lid was tilted {tilt:.0f} degrees")
            for other in ("world", "lamp"):
                if cell.touching("lid", other) > spec.touch_force_n:
                    self._fail("lid_never_down", "the lid was put down on the bench" if other == "world" else "the lid touched the lamp")
        if cell.flow_ml_s > 0.05:
            distance = float(np.linalg.norm(cell.flask_lip()[:2] - flame))
            self.max_pour_flame_m = max(self.max_pour_flame_m, distance)
            if distance > spec.flame_radius_m:
                self._fail("pour_near_flame", f"agar was poured {distance * 100:.0f} cm from the flame")
        for part in ("base", "lid"):
            if cell.touching("flask", part) > spec.touch_force_n:
                self._fail("no_touch", f"the flask touched the dish {'lid' if part == 'lid' else 'base'}")
        for (a, b), (hardest, _) in cell.contacts.items():
            if "flask" in (a[0], b[0]):  # a flask breaks on a hard knock: the largest single contact counts
                self.max_force["flask"] = max(self.max_force["flask"], hardest)
                if hardest > spec.break_force_n:
                    self._fail("intact", f"the flask took a {hardest:.0f} N knock and broke")
        for part, name in (("lid", "lid"), ("base", "dish")):  # thin plastic cracks when squeezed or pressed on: everything the gripper puts on it counts
            squeeze = cell.touching("robot", part)
            self.max_force["dish"] = max(self.max_force["dish"], squeeze)
            if squeeze > spec.crush_force_n:
                self._fail("intact", f"the gripper put {squeeze:.0f} N on the {name} and cracked it")

        for (a, b), (_, total) in cell.contacts.items():
            if a[0] != "robot" and b[0] != "robot":
                continue
            robot, other = (a, b) if a[0] == "robot" else (b, a)
            if a[0] == b[0] == "robot":
                what = "the two arms hit each other"
            elif other[0] in ("world", "lamp"):
                what = f"the {robot[1]} arm hit the {'bench' if other[0] == 'world' else 'lamp'}"
            elif not robot[2]:  # labware is for fingertips only: a hand or a forearm against it is a knock
                what = f"the {robot[1]} arm knocked the {dict(flask='flask', lid='dish lid', base='dish')[other[0]]} with something other than its fingers"
            else:
                continue
            self.max_force["collision"] = max(self.max_force["collision"], total)
            if total > spec.collision_force_n:
                self._fail("no_collision", f"{what} ({total:.0f} N)")

    def report(self) -> dict:
        """Judge the finished plate and list every rule."""
        cell, spec = self.cell, self.spec
        liquid = cell.liquid
        ended = dict(self.violations)

        def fail(rule: str, detail: str) -> None:
            ended.setdefault(rule, {"t": round(cell.time, 2), "detail": detail})

        volume = cell.dish_ml
        low, high = spec.fill_window_ml
        if not low <= volume <= high:
            fail("fill", f"the dish holds {volume:.1f} mL")
        coverage = float(liquid.coverage[0, 0])
        if coverage < spec.min_coverage:
            fail("coverage", f"agar covers {coverage * 100:.0f}% of the floor")
        if cell.spilled_ml > spec.max_spill_ml:
            fail("spill", f"{cell.spilled_ml:.1f} mL was spilled")
        temperature = float(liquid.mean_pour_temperature[0, 0])
        if volume > 0.5 and not spec.pour_temperature_c[0] <= temperature <= spec.pour_temperature_c[1]:
            fail("pour_temperature", f"the agar was poured at {temperature:.0f} C")
        base, flask = cell.base_body, cell.flask_body
        if not cell.lid_seated:
            fail("closed", "the lid is not on the dish")
        elif cell.tilt_deg(base) > 5.0 or cell.speed(base) > 0.02:
            fail("closed", "the dish is not at rest")
        elif cell.touching("robot", "lid") or cell.touching("robot", "base"):
            fail("closed", "a gripper is still holding the dish")
        if cell.tilt_deg(flask) > 5.0 or cell.pos(flask)[2] > 0.004 or cell.speed(flask) > 0.02:
            fail("flask_returned", "the flask is not standing on the bench")
        elif cell.touching("robot", "flask"):
            fail("flask_returned", "a gripper is still holding the flask")
        texts = spec.texts()
        rules = []
        for rule, when, _ in RULES:
            broken = ended.get(rule)
            rules.append({"rule": rule, "judged": when, "text": texts[rule], "ok": broken is None, "t": None if broken is None else broken["t"], "detail": "" if broken is None else broken["detail"]})
        return {
            "passed": not ended,
            "broken": [r["rule"] for r in rules if not r["ok"]],
            "rules": rules,
            "measured": {
                "dish_ml": round(volume, 2),
                "coverage": round(coverage, 3),
                "spilled_ml": round(cell.spilled_ml, 2),
                "flask_left_ml": round(cell.flask_ml, 1),
                "open_s": round(self.open_s, 2),
                "dish_to_flame_cm_max_while_open": round(self.max_dish_flame_m * 100, 1),
                "pour_to_flame_cm_max": round(self.max_pour_flame_m * 100, 1),
                "lid_tilt_deg_max_while_open": round(self.max_lid_tilt_deg, 1),
                "pour_temperature_c": round(temperature, 1),
                "max_force_on_flask_n": round(self.max_force["flask"], 1),
                "max_gripper_force_on_dish_n": round(self.max_force["dish"], 1),
                "max_collision_force_n": round(self.max_force["collision"], 1),
                "sim_seconds": round(cell.time, 2),
            },
        }
