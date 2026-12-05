"""Export the scripted reference protocol for the 3D replay viewer.

    python scripts/export_reference_replay.py

writes ``render/reference_replay.html``: one self-contained page holding the labware geometry from
the specification, the labware poses and liquid state of every control step, and (when source
checkouts of Arena and Isaac Lab are available, see ``tests/arena_offline.py``) the score that
Arena's own progress tracker assigned at each step.

What the page shows is the *scripted, robot-free* reference run of the liquid model. It is not an
Isaac Sim render and no robot or contact physics is involved.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from wetlab_arena.layout import BenchLayout  # noqa: E402
from wetlab_arena.physics.puppet import RecordingBench  # noqa: E402
from wetlab_arena.physics.vessel import body_axis, pour_lip, tilt_angle  # noqa: E402
from wetlab_arena.spec import GRAVITY_M_S2, ML, WetlabSpec  # noqa: E402

CONTROL_DT = 1.0 / 15.0
START_TEMPERATURE_C = 52.0
STREAM_POINTS = 9


def rounded(tensor: torch.Tensor, digits: int = 4) -> list:
    return [round(float(v), digits) for v in tensor.flatten()]


class CapturingBench(RecordingBench):
    """Keeps, for every control step, what the viewer needs to draw it."""

    def __init__(self, *args, **kwargs):
        self.samples: list[dict] = []
        self.stage = "Start"
        super().__init__(*args, **kwargs)
        self._previous_additive_volume = float(self.sim.additive_volume[0])

    def tick(self, steps: int = 1) -> None:
        for _ in range(steps):
            super().tick(1)
            self.samples.append(self._snapshot(self.frames[-1]))

    def _stream(self, lip, velocity, landing_z) -> list:
        """Points along a ballistic stream from ``lip`` until it reaches ``landing_z``."""
        vz, drop = float(velocity[2]), float(lip[2]) - landing_z
        fall_time = (vz + math.sqrt(max(vz * vz + 2.0 * GRAVITY_M_S2 * max(drop, 0.0), 0.0))) / GRAVITY_M_S2
        points = []
        for k in range(STREAM_POINTS):
            t = fall_time * k / (STREAM_POINTS - 1)
            point = lip + velocity * t
            points += [round(float(point[0]), 4), round(float(point[1]), 4), round(float(point[2]) - 0.5 * GRAVITY_M_S2 * t * t, 4)]
        return points

    def _snapshot(self, state) -> dict:
        sim, spec = self.sim, self.spec
        agar, dish, flask, additive = spec.agar, spec.dish, spec.flask, spec.additive_vessel
        plain, with_additive = sim.num_valid_plates()

        flask_axis = body_axis(state.flask_quat)
        flask_theta = tilt_angle(flask_axis)
        lip, direction = pour_lip(state.flask_pos, flask_axis, flask.height_m, flask.neck_inner_radius_m)
        flask_level = lip[0, 2] + sim.flask_vessel.head(flask_theta, sim.flask_volume)[0]

        additive_axis = body_axis(state.additive_quat)
        additive_theta = tilt_angle(additive_axis)
        additive_lip, additive_direction = pour_lip(
            state.additive_pos, additive_axis, additive.height_m, additive.neck_inner_radius_m
        )
        additive_level = additive_lip[0, 2] + sim.additive_vessel.head(additive_theta, sim.additive_volume)[0]

        stream, stream_radius = [], 0.0
        flow = float(sim.flow_rate[0])
        if flow > 0.0:
            _, speed = sim.flask_vessel.outflow(flask_theta, sim.flask_volume, agar.discharge_coefficient)
            velocity = direction[0] * float(speed[0]) * agar.stream_velocity_coefficient + state.flask_lin_vel[0]
            target = int(sim.stream_target[0])
            landing = 0.0
            if target >= 0:
                depth = float(sim.dish_volume[0, target]) / dish.inner_area_m2
                landing = float(state.base_pos[0, target, 2]) + dish.base_floor_m + depth
            stream = self._stream(lip[0], velocity, landing)
            stream_radius = float(sim._stream_radius(sim.flow_rate, speed.clamp(min=0.05))[0])

        additive_stream = []
        additive_volume = float(sim.additive_volume[0])
        if self._previous_additive_volume - additive_volume > 1.0e-10:
            _, speed = sim.additive_vessel.outflow(additive_theta, sim.additive_volume, agar.discharge_coefficient)
            velocity = additive_direction[0] * max(float(speed[0]), 0.05) * agar.stream_velocity_coefficient
            mouth_z = float((state.flask_pos[0] + flask_axis[0] * flask.height_m)[2])
            additive_stream = self._stream(additive_lip[0], velocity, min(mouth_z, float(flask_level)))
        self._previous_additive_volume = additive_volume

        return {
            "t": round(float(sim.time_s[0]), 3),
            "stage": self.stage,
            "flask": rounded(state.flask_pos) + rounded(state.flask_quat),
            "vial": rounded(state.additive_pos) + rounded(state.additive_quat),
            "base": rounded(state.base_pos[0]),
            "baseq": rounded(state.base_quat[0]),
            "lid": rounded(state.lid_pos[0]),
            "vol": rounded(sim.dish_volume[0] / ML, 2),
            "cov": rounded(sim.coverage[0], 3),
            "exp": rounded(sim.dish_exposure_s[0], 2),
            "seated": [int(v) for v in sim.lid_seated[0]],
            "conc": rounded(sim.relative_concentration[0], 3),
            "flaskVol": round(float(sim.flask_volume[0]) / ML, 2),
            "flaskTemp": round(float(sim.flask_temp[0]), 2),
            "flaskLevel": round(float(flask_level), 4),
            "flaskConc": round(float(sim.flask_additive[0] / sim.flask_volume[0].clamp(min=1e-12)), 5),
            "mixed": round(float(sim.flask_mixed[0]), 3),
            "vialVol": round(additive_volume / ML, 2),
            "vialLevel": round(float(additive_level), 4),
            "flow": round(flow / ML, 2),
            "stream": stream,
            "streamR": round(stream_radius, 4),
            "vialStream": additive_stream,
            "valid": [int(plain[0]), int(with_additive[0])],
            "spill": round(float(sim.total_spill[0]) / ML, 2),
        }

    # Label the stages of the reference protocol as it runs.
    def pour_plate_with_stack_lift(self, plate, target_ml, *args, **kwargs):
        kind = "plain" if self.stack_of[plate] == 0 else "antibiotic"
        self.stage = f"Pour {kind} plate {self.level_of[plate] + 1}: lift the stack, pour, drop the lid"
        return super().pour_plate_with_stack_lift(plate, target_ml, *args, **kwargs)

    def return_flask(self):
        self.stage = "Set the flask down"
        return super().return_flask()

    def add_additive(self, *args, **kwargs):
        self.stage = "Add the antibiotic to the remaining agar"
        return super().add_additive(*args, **kwargs)

    def swirl_flask(self, *args, **kwargs):
        self.stage = "Swirl to mix"
        return super().swirl_flask(*args, **kwargs)

    def wait(self, seconds: float) -> None:
        if seconds >= 5.0:
            self.stage = "Let the last plate spread"
        return super().wait(seconds)


def arena_score_trace() -> dict | None:
    """Score and milestone events from Arena's real progress tracker, if Arena's source is available."""
    try:
        import arena_offline

        if arena_offline.unavailable_reason() is not None:
            print("Arena score trace skipped:", arena_offline.unavailable_reason())
            return None
        import test_arena_offline as offline

        _, env_cfg = offline.build()
        replay = offline.run_replay(env_cfg)
    except Exception as error:  # noqa: BLE001 - the render still works without the score trace
        print("Arena score trace skipped:", repr(error))
        return None
    events = [
        {"step": event.step - 1, "criteria": event.criteria_name, "predicate": event.predicate_name}
        for event in replay.tracker.get_events()[0]
    ]
    return {"score": [round(row[0], 4) for row in replay.scores], "events": events, "successStep": replay.success_step}


def main() -> None:
    spec, layout = WetlabSpec(), BenchLayout()
    bench = CapturingBench(spec=spec, layout=layout, dt=CONTROL_DT, substep=True, initial_temperature_c=START_TEMPERATURE_C)
    metrics = bench.run_reference_protocol()
    dish, flask, vial, protocol = spec.dish, spec.flask, spec.additive_vessel, spec.protocol
    arena = arena_score_trace()
    if arena is not None:
        assert len(arena["score"]) == len(bench.samples), "the Arena replay and this recording differ in length"

    def vessel(v) -> dict:
        return {"inner": [list(k) for k in v.inner_profile()], "outer": [list(k) for k in v.outer_profile()], "height": v.height_m}

    data = {
        "dt": CONTROL_DT,
        "geometry": {
            "bench": list(layout.bench_size),
            "flame": list(layout.flame_xy),
            "dish": {
                "baseOuterR": dish.base_outer_radius_m,
                "innerR": dish.inner_radius_m,
                "floor": dish.base_floor_m,
                "baseH": dish.base_height_m,
                "lidOuterR": dish.lid_outer_radius_m,
                "lidInnerR": dish.lid_inner_radius_m,
                "lidTop": dish.lid_top_m,
                "lidH": dish.lid_height_m,
            },
            "flask": vessel(flask),
            "vial": vessel(vial),
        },
        "protocol": {
            "plain": protocol.num_plain_plates,
            "additive": protocol.num_additive_plates,
            "targetMl": protocol.target_fill_ml,
            "fillWindowMl": list(protocol.fill_window_ml),
            "agarMl": protocol.agar_volume_ml,
            "additiveMl": protocol.additive_volume_ml,
            "maxExposureS": protocol.max_open_exposure_s,
            "gelC": spec.agar.gel_point_c,
        },
        "stackOf": bench.stack_of,
        "frames": bench.samples,
        "arena": arena,
        "final": metrics,
    }
    template = (ROOT / "render" / "viewer_template.html").read_text(encoding="utf-8")
    assert "/*__REPLAY_DATA__*/null" in template
    page = template.replace("/*__REPLAY_DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = ROOT / "render" / "reference_replay.html"
    out.write_text(page, encoding="utf-8")
    print(f"{len(bench.samples)} steps, {metrics['simulated_time_s']} s, task_complete={metrics['task_complete']}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
