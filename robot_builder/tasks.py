"""The task ladder: seven jobs at one lab bench, from "does it move" to the full plate-pouring protocol.

Every task is scored 0 to 1 from the physical outcome, with partial credit, and a robot that does
nothing scores 0 on all of them. What a controller is told is the *nominal* scene; the real one is
shifted by a few millimetres per seed, so a design has to be tolerant or has to sense.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from robot_builder import labware, plate
from robot_builder.episode import BREAK_FORCE_N, CRUSH_FORCE_N, TaskScene
from robot_builder.labware import DishStart, SceneLayout
from robot_builder.transforms import fmt
from wetlab_arena.spec import ML, ProtocolSpec, WetlabSpec

BENCH = (0.70, 1.40, 0.04)
HELD_OUT_SEED_BASE = 10_000
TARGET_ML = plate.SPEC.target_ml  # the main track's target fill; the practice rungs pour towards the same number


def _spec(plain: int = 1, additive: int = 0, agar_ml: float = 150.0) -> WetlabSpec:
    return WetlabSpec(protocol=ProtocolSpec(num_plain_plates=plain, num_additive_plates=additive, agar_volume_ml=agar_ml))


def _jitter(rng, xy, amount: float) -> tuple:
    return (float(xy[0] + rng.uniform(-amount, amount)), float(xy[1] + rng.uniform(-amount, amount)))


def _zone(name: str, xy, radius: float, rgba=(0.2, 0.85, 0.35, 0.45)) -> str:
    return f'    <geom name="{name}" class="visual" type="cylinder" pos="{fmt([xy[0], xy[1], 0.0006])}" size="{fmt([radius, 0.0005])}" rgba="{fmt(rgba, 3)}"/>'


def labware_constants(spec: WetlabSpec) -> dict:
    dish, flask, small = spec.dish, spec.flask, spec.additive_vessel

    def flask_dims(f):
        return {
            "base_radius": f.base_outer_diameter_m / 2,
            "neck_radius": f.neck_outer_diameter_m / 2,
            "rim_bead_radius": f.neck_outer_diameter_m / 2 + labware.RIM_BEAD_M,
            "height": f.height_m,
            "neck_starts_at_z": round(f.shoulder_z_m, 4),
            "empty_mass_kg": round(f.glass_mass_kg, 4),
        }

    return {
        "dish_base": {"radius": dish.base_outer_radius_m, "height": dish.base_height_m, "mass_kg": round(dish.base_mass_kg, 4)},
        "dish_lid": {"radius": dish.lid_outer_radius_m, "height": dish.lid_height_m, "mass_kg": round(dish.lid_mass_kg, 4), "sits_at_z_above_base_origin": round(dish.lid_seat_offset_m, 4)},
        "stack_pitch": round(dish.stack_pitch_m, 4),
        "flask": flask_dims(flask),
        "additive_vessel": flask_dims(small),
        "crush_limit_n": CRUSH_FORCE_N,
        "break_limit_n": BREAK_FORCE_N,
    }


def fill_score(volume_ml: float, target_ml: float = TARGET_ML) -> float:
    error = abs(volume_ml - target_ml)
    return 1.0 if error <= 2.0 else max(0.0, 1.0 - (error - 2.0) / 10.0)


class Task:
    id = ""
    tier = 0
    title = ""
    budget = 0.0
    time_limit_s = 30.0
    goal = ""
    scoring = ""
    jitter_m = 0.0
    version = "1"  # goes up when what a score on this task means changes
    stand_s = 0.0  # how long the scene stands after the controller stops, before it is judged
    bench = BENCH
    held_out = tuple(HELD_OUT_SEED_BASE + i for i in range(20))  # the seeds a submission is scored on

    def scene(self, rng) -> TaskScene:
        raise NotImplementedError

    def scene_for(self, seed: int, rng) -> TaskScene:
        """The scene of one seed. ``rng`` is the episode's generator, which every task but the plate task draws its scene from."""
        return self.scene(rng)

    def runtime_info(self, ep) -> dict:
        """More of ``info["task"]``, known only once the episode exists."""
        return {}

    def begin(self, ep) -> None:
        ep.task_state = {}

    def update(self, ep) -> None:
        pass

    def finish(self, ep) -> dict:
        raise NotImplementedError

    # shared helpers
    @staticmethod
    def flask_down(ep) -> bool:
        body = ep.flask_body
        return bool(ep.tilt_deg(body) < 5.0 and ep.pos(body)[2] < 0.004 and not ep.touching("flask", "flask") and ep.speed(body) < 0.02)

    def nominal(self, spec: WetlabSpec, objects: dict, extra: dict | None = None) -> dict:
        return {
            "bench": {"x": [0.0, self.bench[0]], "y": [-self.bench[1] / 2, self.bench[1] / 2], "top_z": 0.0},
            "objects_nominal": objects,
            "position_jitter_m": self.jitter_m,
            "labware": labware_constants(spec),
            **(extra or {}),
        }


class Reach(Task):
    id, tier, title = "t1_reach", 1, "Bring-up: touch three points"
    budget, time_limit_s = 400.0, 30.0
    goal = (
        "Three points float above the bench. Bring any part of the robot within 15 mm of the first and keep it there "
        "for 0.5 s, then the second, then the third. Their exact positions change with the seed and are given to the "
        "controller in info['task']['targets'] (bench frame, metres)."
    )
    scoring = "score = points reached in order / 3."
    NOMINAL = ((0.30, -0.25, 0.20), (0.50, 0.05, 0.08), (0.20, 0.25, 0.30))
    RADIUS, DWELL = 0.015, 0.5

    def scene(self, rng) -> TaskScene:
        spec = _spec()
        targets = [[float(c + rng.uniform(-0.03, 0.03)) for c in point] for point in self.NOMINAL]
        markers = "\n".join(
            f'    <geom name="target_{i}" class="visual" type="sphere" pos="{fmt(t)}" size="{self.RADIUS}" rgba="{fmt((0.95, 0.3 + 0.25 * i, 0.15, 0.55), 3)}"/>' for i, t in enumerate(targets)
        )
        return TaskScene(spec, SceneLayout(bench_size=BENCH), self.nominal(spec, {}, {"targets": targets, "target_radius_m": self.RADIUS, "dwell_s": self.DWELL}), markers)

    def begin(self, ep) -> None:
        ep.task_state = {"index": 0, "dwell": 0.0, "reached_at": [], "closest": [float("inf")] * 3}

    def update(self, ep) -> None:
        state = ep.task_state
        if state["index"] >= 3:
            return
        target = ep.model.geom(f"target_{state['index']}").id
        nearest = min((mujoco.mj_geomDistance(ep.model, ep.data, g, target, 0.3, None) for g in ep.robot_geoms), default=0.3)
        state["closest"][state["index"]] = min(state["closest"][state["index"]], nearest + self.RADIUS)
        state["dwell"] = state["dwell"] + 0.02 if nearest <= 0.0 else 0.0
        if state["dwell"] >= self.DWELL:
            state["reached_at"].append(round(ep.time, 2))
            state["index"] += 1
            state["dwell"] = 0.0

    def finish(self, ep) -> dict:
        state = ep.task_state
        return {
            "score": state["index"] / 3.0,
            "success": state["index"] == 3,
            "components": {"points_reached": state["index"]},
            "metrics": {"reached_at_s": state["reached_at"], "closest_approach_m": [None if not math.isfinite(c) else round(c, 4) for c in state["closest"]]},
        }


class Push(Task):
    id, tier, title = "t2_push", 2, "Move a closed dish into a zone"
    budget, time_limit_s, jitter_m = 400.0, 40.0, 0.008
    goal = (
        "A lidded Petri dish stands on the bench. Get it into the green zone (30 mm radius) by any means: push it, "
        "carry it, drive it there. It must end upright, on the bench, with its lid still on."
    )
    scoring = "inside the zone = 1; otherwise 0.8 x the fraction of the distance covered. Halved if the lid came off or the dish tipped, halved again if it was crushed."
    START, TARGET, ZONE = (0.20, -0.15), (0.50, 0.20), 0.030

    def scene(self, rng) -> TaskScene:
        spec = _spec()
        layout = SceneLayout(bench_size=BENCH, dishes=(DishStart(0, _jitter(rng, self.START, self.jitter_m)),))
        objects = {"dish_base_00": [*self.START, 0.0], "dish_lid_00": [*self.START, spec.dish.lid_seat_offset_m]}
        return TaskScene(spec, layout, self.nominal(spec, objects, {"target_xy": list(self.TARGET), "zone_radius_m": self.ZONE}), _zone("zone", self.TARGET, self.ZONE))

    def begin(self, ep) -> None:
        ep.task_state = {"start": ep.pos(ep.base_body[0])[:2]}

    def finish(self, ep) -> dict:
        base = ep.base_body[0]
        target = np.array(self.TARGET)
        start_distance = float(np.linalg.norm(ep.task_state["start"] - target))
        distance = float(np.linalg.norm(ep.pos(base)[:2] - target))
        inside = distance <= self.ZONE
        intact = ep.lid_seated(0) and ep.tilt_deg(base) < 5.0 and abs(ep.pos(base)[2]) < 0.005
        crushed = bool({("base", 0), ("lid", 0)} & ep.crushed)
        progress = min(1.0, max(0.0, 1.0 - distance / start_distance))
        score = (1.0 if inside else 0.8 * progress) * (1.0 if intact else 0.5) * (0.5 if crushed else 1.0)
        return {
            "score": score,
            "success": inside and intact and not crushed,
            "components": {"in_zone": inside, "progress": round(progress, 3), "lid_on_and_upright": intact, "crushed": crushed},
            "metrics": {"distance_to_target_m": round(distance, 4)},
        }


class Lid(Task):
    id, tier, title = "t3_lid", 3, "Lift a lid, hold it as a shield, put it back"
    budget, time_limit_s, jitter_m = 500.0, 40.0, 0.005
    goal = (
        "A lidded dish stands on the bench. Lift the lid at least 40 mm clear of its seat and hold it over the dish "
        "(lid centre within 60 mm of the dish centre, tilted less than 20 degrees) for 3 s without moving the base, "
        "then put the lid back on and let go. This is the one-handed 'lid as a shield' move of sterile plate work."
    )
    scoring = "0.5 x (longest hold / 3 s) + 0.5 x that fraction again if the lid ends seated and released. x0.7 if the base moved more than 10 mm, x0.5 if anything was crushed."
    DISH, LIFT, RADIUS, HOLD = (0.30, 0.00), 0.040, 0.060, 3.0

    def scene(self, rng) -> TaskScene:
        spec = _spec()
        layout = SceneLayout(bench_size=BENCH, dishes=(DishStart(0, _jitter(rng, self.DISH, self.jitter_m)),))
        objects = {"dish_base_00": [*self.DISH, 0.0], "dish_lid_00": [*self.DISH, spec.dish.lid_seat_offset_m]}
        return TaskScene(spec, layout, self.nominal(spec, objects, {"lift_m": self.LIFT, "hold_s": self.HOLD}))

    def begin(self, ep) -> None:
        ep.task_state = {"base_start": ep.pos(ep.base_body[0]), "hold": 0.0, "best": 0.0, "max_lift": 0.0}

    def update(self, ep) -> None:
        state, dish = ep.task_state, ep.scene.spec.dish
        base, lid = ep.pos(ep.base_body[0]), ep.pos(ep.lid_body[0])
        lift = lid[2] - base[2] - dish.lid_seat_offset_m
        state["max_lift"] = max(state["max_lift"], float(lift))
        shielding = lift >= self.LIFT and np.linalg.norm(lid[:2] - base[:2]) <= self.RADIUS and ep.tilt_deg(ep.lid_body[0]) < 20.0
        state["hold"] = state["hold"] + 0.02 if shielding else 0.0
        state["best"] = max(state["best"], state["hold"])

    def finish(self, ep) -> dict:
        state = ep.task_state
        held = min(1.0, state["best"] / self.HOLD)
        base_moved = float(np.linalg.norm(ep.pos(ep.base_body[0]) - state["base_start"]))
        reseated = ep.lid_seated(0) and not ep.touching("lid", 0) and ep.speed(ep.lid_body[0]) < 0.02
        crushed = bool({("base", 0), ("lid", 0)} & ep.crushed)
        score = (0.5 * held + 0.5 * held * reseated) * (1.0 if base_moved <= 0.010 else 0.7) * (0.5 if crushed else 1.0)
        return {
            "score": score,
            "success": held >= 1.0 and reseated and base_moved <= 0.010 and not crushed,
            "components": {"hold_fraction": round(held, 3), "reseated_and_released": bool(reseated), "base_still": base_moved <= 0.010, "crushed": crushed},
            "metrics": {"longest_hold_s": round(state["best"], 2), "max_lift_m": round(state["max_lift"], 4), "base_moved_m": round(base_moved, 4)},
        }


class Carry(Task):
    id, tier, title = "t4_carry", 4, "Carry a flask of hot agar over a sill"
    budget, time_limit_s, jitter_m = 1200.0, 60.0, 0.005
    goal = (
        "A 500 mL Erlenmeyer flask holding 150 mL of molten agar stands on one side of a 60 mm sill that crosses the "
        "bench. Set it down upright inside the green zone (40 mm radius) on the other side and let go. Do not spill, "
        "do not break it."
    )
    scoring = "(0.6 x fraction of the distance covered + 0.4 if placed upright in the zone and released) x max(0, 1 - spilled mL / 20). 0 if the flask breaks."
    START, TARGET, ZONE = (0.20, -0.35), (0.50, 0.30), 0.040
    SILL = {"name": "sill", "pos": (0.35, 0.0, 0.03), "size": (0.35, 0.01, 0.03)}

    def scene(self, rng) -> TaskScene:
        spec = _spec()
        layout = SceneLayout(bench_size=BENCH, flask_xy=_jitter(rng, self.START, self.jitter_m), fixtures=(self.SILL,))
        extra = {"target_xy": list(self.TARGET), "zone_radius_m": self.ZONE, "sill": {"y": [-0.01, 0.01], "height": 0.06}, "agar_ml": spec.protocol.agar_volume_ml}
        return TaskScene(spec, layout, self.nominal(spec, {"flask": [*self.START, 0.0]}, extra), _zone("zone", self.TARGET, self.ZONE), True, float(1 + rng.uniform(-0.03, 0.03)))

    def begin(self, ep) -> None:
        ep.task_state = {"start": ep.pos(ep.flask_body)[:2]}

    def finish(self, ep) -> dict:
        target = np.array(self.TARGET)
        start_distance = float(np.linalg.norm(ep.task_state["start"] - target))
        distance = float(np.linalg.norm(ep.pos(ep.flask_body)[:2] - target))
        progress = min(1.0, max(0.0, 1.0 - distance / start_distance))
        placed = distance <= self.ZONE and self.flask_down(ep)
        spilled = float(ep.liquid.total_spill[0]) / ML
        broken = "flask" in ep.broken
        score = 0.0 if broken else (0.6 * progress + 0.4 * placed) * max(0.0, 1.0 - spilled / 20.0)
        return {
            "score": score,
            "success": placed and spilled <= 1.0 and not broken,
            "components": {"progress": round(progress, 3), "placed_upright_and_released": bool(placed), "broken": broken},
            "metrics": {"distance_to_target_m": round(distance, 4), "spilled_ml": round(spilled, 2), "flask_tilt_deg": round(ep.tilt_deg(ep.flask_body), 1)},
        }


class Pour(Task):
    id, tier, title = "t5_pour", 5, "Pour 20 mL into an open dish"
    budget, time_limit_s, jitter_m = 1500.0, 90.0, 0.005
    goal = (
        "An open Petri dish stands on the bench, its lid beside it. A 500 mL flask holds about 150 mL of molten agar "
        "(the exact amount varies by a few percent). Pour 20 mL into the dish and put the flask back down upright, "
        "anywhere on the bench. Outflow rises steeply with tilt near the pouring angle: a few degrees too far empties "
        "the flask."
    )
    scoring = "fill score (1 within 2 mL of 20 mL, falling to 0 at 12 mL off) x max(0, 1 - spilled mL / 10) x (0.85 + 0.15 if the flask ends upright on the bench and released). 0 if the flask breaks."
    DISH, LID, FLASK = (0.40, 0.10), (0.40, 0.26), (0.30, -0.20)

    def scene(self, rng) -> TaskScene:
        spec = _spec()
        dish_xy = _jitter(rng, self.DISH, self.jitter_m)
        layout = SceneLayout(bench_size=BENCH, dishes=(DishStart(0, dish_xy, lid_on=False, lid_xy=self.LID),), flask_xy=_jitter(rng, self.FLASK, self.jitter_m))
        objects = {"dish_base_00": [*self.DISH, 0.0], "dish_lid_00": [*self.LID, 0.0], "flask": [*self.FLASK, 0.0]}
        extra = {"target_ml": TARGET_ML, "agar_ml": spec.protocol.agar_volume_ml, "agar_ml_tolerance": 0.03}
        return TaskScene(spec, layout, self.nominal(spec, objects, extra), "", True, float(1 + rng.uniform(-0.03, 0.03)))

    def finish(self, ep) -> dict:
        volume = float(ep.liquid.dish_volume[0, 0]) / ML
        spilled = float(ep.liquid.total_spill[0]) / ML
        down = self.flask_down(ep)
        broken = "flask" in ep.broken
        base = ep.base_body[0]
        dish_ok = ep.tilt_deg(base) < 5.0 and abs(ep.pos(base)[2]) < 0.005
        score = 0.0 if broken else fill_score(volume) * max(0.0, 1.0 - spilled / 10.0) * (0.85 + 0.15 * down) * (1.0 if dish_ok else 0.5)
        return {
            "score": score,
            "success": abs(volume - TARGET_ML) <= 2.0 and spilled <= 1.0 and down and dish_ok and not broken,
            "components": {"fill_score": round(fill_score(volume), 3), "flask_down": bool(down), "dish_upright": bool(dish_ok), "broken": broken},
            "metrics": {"dish_ml": round(volume, 2), "spilled_ml": round(spilled, 2), "flask_left_ml": round(float(ep.liquid.flask_volume[0]) / ML, 1)},
        }


class Plate(Task):
    """The main track's episode with a kit-built robot in place of the two stock arms; see ``robot_builder.plate``."""

    id, tier, title = "t6_plate", 6, "Pour one plate, judged by the 14 rules of the main track"
    version = "2"  # 2: the main track's bench, seeds, rules and score card; 1: a fractional score of this track's own
    budget = 2000.0
    time_limit_s, stand_s = plate.TIME_LIMIT_S, plate.STAND_S
    jitter_m = plate.LAYOUT.jitter_m
    bench = plate.LAYOUT.bench_size
    held_out = tuple(plate.HELD_OUT_SEEDS)
    main_track = True  # results are written as the main track writes them
    goal = (
        "This is the benchmark of the main track (`wetlab_bench`), with your robot in place of its two stock arms. A lidded "
        "Petri dish, a 500 mL flask of molten agar and a spirit lamp stand on the bench. Lift the lid, pour about "
        f"{plate.SPEC.target_ml:g} mL into the dish, put the lid back, set the flask down, and let go of everything. The plate is "
        f"accepted only if all {len(plate.RULES)} rules of sterile technique and plate quality below are kept; the rules, their numbers and "
        "the monitor that checks them are the main track's own. When your controller stops (or the time limit is reached) "
        f"the plate stands for {plate.STAND_S:g} s, still watched, and is then judged."
    )
    scoring = (
        f"accepted or rejected, as on the main track: score 1 if all {len(plate.RULES)} rules are kept, else 0, with the number of rules kept "
        "reported beside it. No partial credit. Over the held-out seeds a submission's headline is the main track's time score: accepted plates "
        f"per hour of bench time against a par of {plate.SCORE.par_plates_per_hour:g}, computed by the main track's own function. The result file has "
        f"the main track's layout (`policy`, `accepted`, `{'`, `'.join(plate.RESULT_KEYS)}`, `episodes` with "
        f"`{'`, `'.join(key for key in plate.EPISODE_KEYS if key not in ('seed', 'ended', 'error'))}`), plus one key `builder` for the design's cost, mass, rung and hardware check."
    )

    def scene_for(self, seed: int, rng) -> TaskScene:
        spec = _spec(agar_ml=plate.AGAR_ML)
        drawn = plate.seed_scene(seed)
        dish, flask, flame = plate.LAYOUT.dish_xy, plate.LAYOUT.flask_xy, plate.LAYOUT.flame_xy
        objects = {"dish_base_00": [*dish, 0.0], "dish_lid_00": [*dish, round(spec.dish.lid_seat_offset_m, 4)], "flask": [*flask, 0.0], "alcohol_lamp": [*flame, 0.0]}
        return TaskScene(spec, plate.scene_layout(drawn), self.nominal(spec, objects, plate.task_info()), "", True, drawn["agar_scale"], 1.0, drawn["liquid_seed"], plate.bench_labware)

    def scene(self, rng) -> TaskScene:
        return self.scene_for(0, rng)

    def runtime_info(self, ep) -> dict:
        # the two start quantities the main track tells a policy (``wetlab_bench.policy.describe``)
        return {"agar_ml_at_start": round(float(ep.liquid.flask_volume[0]) / ML, 1), "agar_c_at_start": round(float(ep.liquid.flask_temp[0]), 1)}

    def begin(self, ep) -> None:
        ep.task_state = {"judge": plate.PlateJudge(ep)}
        ep.task_state["judge"].begin()

    def update(self, ep) -> None:
        ep.task_state["judge"].update()

    def finish(self, ep) -> dict:
        report = ep.task_state["judge"].report()
        return {
            "score": 1.0 if report["passed"] else 0.0,
            "success": bool(report["passed"]),
            "components": {"rules_kept": report["rules_kept"], "rules": len(report["rules"]), "broken": report["broken"]},
            "metrics": report["measured"],
            "report": report,
        }


class Protocol(Task):
    id, tier, title = "t7_protocol", 7, "The whole protocol: six plates, antibiotic in the second half"
    budget, time_limit_s, jitter_m = 4000.0, 600.0, 0.005
    goal = (
        "Two stacks of three lidded dishes, a flask with 150 mL of molten agar, a small flask with 5 mL of antibiotic "
        "solution, and a spirit lamp. Pour three plain plates; then tip the antibiotic into the agar flask and swirl "
        "it until mixed; then pour three antibiotic plates. Every plate needs 15 to 25 mL covering the whole floor, "
        "its own lid back on, at most 15 s of unshielded exposure, and must be poured before the agar gels. Spill "
        "less than 3 mL in total and end with the flask upright on the bench."
    )
    scoring = "valid plates / 6 x max(0, 1 - spilled mL / 40). A plate counts only in its own half (plain first, antibiotic second)."
    PLAIN, ADDITIVE, FLASK, SMALL, LAMP = (0.24, 0.06), (0.24, 0.22), (0.24, -0.22), (0.34, -0.10), (0.46, 0.14)

    def scene(self, rng) -> TaskScene:
        spec = WetlabSpec()
        dishes, objects = [], {}
        for stack, xy in enumerate((self.PLAIN, self.ADDITIVE)):
            actual = _jitter(rng, xy, self.jitter_m)
            for level in range(3):
                k = stack * 3 + level
                dishes.append(DishStart(k, actual, level))
                z = level * spec.dish.stack_pitch_m
                objects[labware.base_name(k)] = [*xy, round(z, 4)]
                objects[labware.lid_name(k)] = [*xy, round(z + spec.dish.lid_seat_offset_m, 4)]
        layout = SceneLayout(bench_size=BENCH, dishes=tuple(dishes), flask_xy=_jitter(rng, self.FLASK, self.jitter_m), additive_xy=_jitter(rng, self.SMALL, self.jitter_m), lamp_xy=self.LAMP)
        objects.update({"flask": [*self.FLASK, 0.0], "additive_vessel": [*self.SMALL, 0.0], "alcohol_lamp": [*self.LAMP, 0.0]})
        protocol = spec.protocol
        extra = {
            "plain_plates": [0, 1, 2],
            "antibiotic_plates": [3, 4, 5],
            "target_ml": protocol.target_fill_ml,
            "accepted_ml": list(protocol.fill_window_ml),
            "agar_ml": protocol.agar_volume_ml,
            "antibiotic_ml": protocol.additive_volume_ml,
            "max_open_exposure_s": protocol.max_open_exposure_s,
            "shield_height_m": spec.sterile_field.shield_height_m,
            "lamp": {"radius": labware.LAMP_RADIUS_M, "height": labware.LAMP_HEIGHT_M},
        }
        return TaskScene(spec, layout, self.nominal(spec, objects, extra), "", True, float(1 + rng.uniform(-0.03, 0.03)))

    def finish(self, ep) -> dict:
        liquid = ep.liquid
        metrics = liquid.episode_metrics(0)
        valid = metrics["valid_plain_plates"] + metrics["valid_additive_plates"]
        crushed = len({k for kind, k in ep.crushed})
        broken = bool(ep.broken)
        score = 0.0 if broken else max(0, valid - crushed) / 6.0 * max(0.0, 1.0 - metrics["total_spill_ml"] / 40.0)
        return {
            "score": score,
            "success": bool(metrics["task_complete"] and not crushed and not broken),
            "components": {"valid_plain": metrics["valid_plain_plates"], "valid_antibiotic": metrics["valid_additive_plates"], "crushed_dishes": crushed, "broken": broken},
            "metrics": {k: metrics[k] for k in ("total_spill_ml", "flask_remaining_ml", "plate_volume_ml", "plate_coverage", "plate_open_exposure_s", "additive_delivered_ml", "additive_mixed_fraction", "flask_gelled")},
        }


TASKS = {task.id: task for task in (Reach(), Push(), Lid(), Carry(), Pour(), Plate(), Protocol())}
ALIASES = {f"t{task.tier}": task.id for task in TASKS.values()}


def get_task(name: str) -> Task:
    key = ALIASES.get(name.lower(), name.lower())
    if key not in TASKS:
        raise KeyError(f"unknown task {name!r}; tasks are: {', '.join(TASKS)}")
    return TASKS[key]
