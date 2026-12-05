"""Tests of the liquid model and scoring that need no simulator.

They drive ``LiquidSim`` with scripted rigid-body motion (``KinematicBench``). They show that
the scoring accepts a correct protocol and rejects shortcuts; they do not show that the model
matches a real pour. That takes calibration data.
"""

import math

import pytest
import torch

from wetlab_arena.physics.liquid_sim import LiquidSim
from wetlab_arena.physics.puppet import KinematicBench
from wetlab_arena.physics.vessel import TiltedVessel
from wetlab_arena.spec import ERLENMEYERS, FULL_VIDEO_PROTOCOL, ML, ProtocolSpec, WetlabSpec


def total_agar_ml(sim: LiquidSim) -> float:
    """All agar and additive, wherever it is, for conservation checks."""
    inside = sim.flask_volume[0] + sim.dish_volume[0].sum() + sim.additive_volume[0]
    lost = sim.total_spill[0] + sim.additive_spilled[0]
    return float(inside + lost) / ML


@pytest.fixture(scope="module")
def reference():
    bench = KinematicBench()
    start_ml = total_agar_ml(bench.sim)
    metrics = bench.run_reference_protocol()
    return bench, metrics, start_ml


# -- vessel hydrostatics --------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ERLENMEYERS))
def test_vessel_capacity_matches_analytic_volume(name):
    flask = ERLENMEYERS[name]
    (z0, r0), (z1, r1), (z2, _) = flask.inner_profile()
    analytic = math.pi * (z1 - z0) / 3.0 * (r0 * r0 + r0 * r1 + r1 * r1) + math.pi * r1 * r1 * (z2 - z1)
    assert TiltedVessel(flask.inner_profile()).capacity == pytest.approx(analytic, rel=2.0e-3)


def test_upright_vessel_holds_its_capacity_and_inverted_holds_nothing():
    vessel = TiltedVessel(ERLENMEYERS["erlenmeyer_500"].inner_profile())
    assert float(vessel.hold_volume(torch.tensor([0.0]))) == pytest.approx(vessel.capacity, rel=1.0e-3)
    assert float(vessel.hold_volume(torch.tensor([math.pi]))) == pytest.approx(0.0, abs=1.0e-9)


def test_hold_volume_decreases_with_tilt_and_outflow_grows_with_tilt():
    vessel = TiltedVessel(ERLENMEYERS["erlenmeyer_500"].inner_profile())
    theta = torch.linspace(0.0, math.pi, 91)
    hold = vessel.hold_volume(theta)
    assert torch.all(hold[1:] <= hold[:-1] + 1.0e-9)
    volume = torch.full_like(theta, 150.0 * ML)
    flow, _ = vessel.outflow(theta, volume, 0.62)
    pouring = flow > 0
    assert not pouring[0] and pouring[-1]
    onset = int(pouring.float().argmax())
    assert torch.all(flow[onset + 1 : onset + 15] >= flow[onset : onset + 14])


def test_tilted_cylinder_hold_volume_matches_closed_form():
    radius, height = 0.04, 0.02
    vessel = TiltedVessel(((0.0, radius), (height, radius)))
    tilt = math.radians(10.0)  # shallow enough that the floor stays covered
    expected = math.pi * radius**2 * (height - radius * math.tan(tilt))
    assert float(vessel.hold_volume(torch.tensor([tilt]))) == pytest.approx(expected, rel=0.02)


# -- the protocol as scored -----------------------------------------------------------------


def test_reference_protocol_succeeds(reference):
    _, metrics, _ = reference
    assert metrics["task_complete"], metrics
    assert metrics["valid_plain_plates"] == 3 and metrics["valid_additive_plates"] == 3
    assert metrics["total_spill_ml"] <= 0.5


def test_volume_is_conserved(reference):
    bench, _, start_ml = reference
    assert total_agar_ml(bench.sim) == pytest.approx(start_ml, abs=0.05)


def test_reference_is_deterministic(reference):
    _, metrics, _ = reference
    again = KinematicBench().run_reference_protocol()
    assert again == metrics


def test_doing_nothing_fails():
    bench = KinematicBench()
    bench.wait(5.0)
    metrics = bench.sim.episode_metrics(0)
    assert not metrics["task_complete"] and metrics["valid_plain_plates"] == 0
    assert metrics["total_spill_ml"] == 0.0 and metrics["plate_open_exposure_s"] == [0.0] * 6


def test_pouring_on_closed_lids_spills_and_fails():
    bench = KinematicBench()
    bench.pour_into(2, 21.0)  # top plate of the plain stack, lid still on
    metrics = bench.sim.episode_metrics(0)
    assert metrics["spill_on_lids_ml"] > 15.0
    assert metrics["plate_volume_ml"][2] == 0.0 and not metrics["task_complete"]


def test_dumping_everything_into_one_plate_fails():
    bench = KinematicBench()
    bench.move_lid_stack(0, (0.0, 0.05, 0.05))
    bench.pour_into(0, 140.0, timeout_s=60.0)
    bench.move_lid_stack(0, (0.0, -0.05, -0.05))
    metrics = bench.sim.episode_metrics(0)
    assert metrics["plate_volume_ml"][0] > 60.0
    assert metrics["spill_from_dishes_ml"] > 1.0  # more than the dish can hold
    assert not metrics["plate_checks"]["fill"][0] and not metrics["task_complete"]


def test_additive_before_plain_plates_leaves_no_plain_plates():
    bench = KinematicBench()
    bench.add_additive()
    bench.move_flask_to(bench.flask_home + torch.tensor([0.0, 0.0, 0.05]), 0.3)
    bench.swirl_flask()
    for plate in range(6):
        bench.pour_plate_with_stack_lift(plate, 21.0)
    bench.return_flask()
    bench.wait(8.0)
    metrics = bench.sim.episode_metrics(0)
    assert metrics["valid_plain_plates"] == 0 and not metrics["task_complete"]


def test_additive_into_hot_agar_is_destroyed():
    bench = KinematicBench(initial_temperature_c=70.0)
    bench.add_additive()
    metrics = bench.sim.episode_metrics(0)
    assert metrics["additive_destroyed_by_heat_ml"] > 4.0
    assert not bool(bench.sim.additive_ready[0])


def test_unmixed_additive_is_not_ready():
    bench = KinematicBench()
    bench.add_additive()
    assert float(bench.sim.flask_mixed[0]) < 0.2 and not bool(bench.sim.additive_ready[0])
    bench.move_flask_to(bench.flask_home + torch.tensor([0.0, 0.0, 0.05]), 0.3)
    bench.swirl_flask()
    assert bool(bench.sim.additive_ready[0])


def test_leaving_lids_off_fails_on_exposure_and_lidding():
    bench = KinematicBench()
    bench.move_lid_stack(0, (0.0, 0.30, 0.0), seconds=1.0)  # set the lid and upper stack well aside
    bench.pour_into(0, 21.0)
    bench.return_flask()
    bench.wait(20.0)
    checks = bench.sim.episode_metrics(0)["plate_checks"]
    assert checks["fill"][0] and not checks["lidded"][0] and not checks["exposure"][0]


def test_short_pour_needs_a_swirl_to_cover():
    bench = KinematicBench()
    bench.move_lid_stack(0, (0.0, 0.05, 0.05))
    bench.pour_into(0, 16.0)
    bench.wait(6.0)
    before = float(bench.sim.coverage[0, 0])
    assert before < 0.9
    bench.swirl_dish(0)
    assert float(bench.sim.coverage[0, 0]) >= 0.97
    assert float(bench.sim.dish_spilled[0, 0]) == 0.0


def test_over_tilting_a_liquid_plate_spills_it():
    bench = KinematicBench()
    bench.move_lid_stack(0, (0.0, 0.05, 0.05))
    bench.pour_into(0, 21.0)
    bench.swirl_dish(0, tilt_deg=25.0, seconds=2.0)
    assert float(bench.sim.dish_spilled[0, 0]) / ML > 2.0


def test_agar_gels_in_the_flask_when_left_too_long():
    spec = WetlabSpec(protocol=ProtocolSpec(thermal_time_scale=200.0))
    bench = KinematicBench(spec)
    bench.wait(20.0)  # more than an hour of cooling at 200x
    assert bool(bench.sim.flask_gelled[0])
    bench.move_lid_stack(0, (0.0, 0.05, 0.05))
    bench.pour_into(0, 21.0, timeout_s=5.0)
    assert float(bench.sim.dish_volume[0, 0]) == 0.0


def test_plates_set_and_then_tolerate_tilting():
    spec = WetlabSpec(protocol=ProtocolSpec(thermal_time_scale=100.0))
    bench = KinematicBench(spec)
    bench.move_lid_stack(0, (0.0, 0.05, 0.05))
    bench.pour_into(0, 21.0)
    bench.wait(6.0)
    assert bool(bench.sim.dish_set[0, 0])
    bench.swirl_dish(0, tilt_deg=40.0, seconds=1.0)
    assert float(bench.sim.dish_spilled[0, 0]) == 0.0


def test_batched_environments_match_single_environment(reference):
    """Two environments given identical motion must evolve identically."""
    bench = KinematicBench()
    batched = LiquidSim(bench.spec, num_envs=2)
    batched.flask_temp[:] = bench.sim.flask_temp[0]
    bench.move_lid_stack(0, (0.0, 0.05, 0.05))
    original_step = bench.sim.step

    def step_both(state, dt):
        original_step(state, dt)
        doubled = type(state)(**{k: torch.cat([v, v], dim=0) for k, v in vars(state).items()})
        batched.step(doubled, dt)

    bench.sim.step = step_both
    bench.pour_into(0, 21.0)
    assert torch.allclose(batched.dish_volume[0], bench.sim.dish_volume[0], atol=1.0e-9)
    assert torch.allclose(batched.dish_volume[1], bench.sim.dish_volume[0], atol=1.0e-9)
    assert torch.allclose(batched.flask_volume, bench.sim.flask_volume.expand(2), atol=1.0e-9)


def test_full_video_protocol_is_well_formed():
    spec = WetlabSpec(protocol=FULL_VIDEO_PROTOCOL)
    assert spec.flask.name == "erlenmeyer_1000" and spec.protocol.num_plates == 24
    sim = LiquidSim(spec, num_envs=1)
    assert float(sim.flask_volume[0]) / ML == pytest.approx(500.0)


def test_reference_succeeds_at_arena_control_rate_with_substepping():
    """Arena's default control rate is 15 Hz; the liquid model sub-steps inside each control step."""
    bench = KinematicBench(dt=1.0 / 15.0, substep=True)
    start_ml = total_agar_ml(bench.sim)
    metrics = bench.run_reference_protocol()
    assert metrics["task_complete"], metrics
    assert total_agar_ml(bench.sim) == pytest.approx(start_ml, abs=0.05)


def test_substepping_matches_fine_stepping_for_the_same_motion():
    """A pour integrated at 15 Hz with sub-steps lands close to the same motion integrated at 150 Hz."""
    volumes = []
    for dt, substep in ((1.0 / 150.0, False), (1.0 / 15.0, True)):
        bench = KinematicBench(dt=dt, substep=substep)
        bench.move_lid_stack(0, (0.0, 0.05, 0.05), seconds=0.4)
        flask, dish = bench.spec.flask, bench.spec.dish
        from wetlab_arena.physics.puppet import tilted_vessel_pose

        lip = bench.base_pos[0] + torch.tensor([0.0, -0.015, dish.base_height_m + 0.03])
        for i in range(round(6.0 / dt)):
            t = (i + 1) * dt
            # Open-loop: tilt to 93 degrees over 3 s, hold 1 s, return over 2 s.
            tilt = math.radians(93.0) * min(t / 3.0, 1.0) if t <= 4.0 else math.radians(93.0) * max(0.0, 1.0 - (t - 4.0) / 2.0)
            bench.flask_pos, bench.flask_quat = tilted_vessel_pose(lip, tilt, (0.0, 1.0), flask.height_m, flask.neck_inner_radius_m)
            bench.tick()
        volumes.append(float(bench.sim.dish_volume[0, 0]) / ML)
    assert volumes[0] > 5.0
    assert volumes[1] == pytest.approx(volumes[0], rel=0.05)
