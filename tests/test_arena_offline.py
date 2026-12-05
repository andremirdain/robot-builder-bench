"""The environment as Arena sees it, checked with Arena's own code but without a simulator.

Two things are covered here that the pure liquid-model tests cannot reach:

* Arena's real factory and ``ArenaEnvBuilder`` accept the environment and compose its config.
* Arena's real ``ProgressTracker``, built from that config exactly as the environment builds it,
  awards the milestones and declares success when a stand-in environment replays the scripted
  reference protocol, and does neither when nothing happens.

The stand-in environment supplies rigid-body poses only. Whether a robot can produce those poses,
and whether PhysX keeps the dishes stacked, is what ``tests/test_in_simulator.py`` is for.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

import arena_offline

pytestmark = pytest.mark.skipif(arena_offline.unavailable_reason() is not None, reason=str(arena_offline.unavailable_reason()))

CONTROL_DT = 1.0 / 15.0
START_TEMPERATURE_C = 52.0


# ---------------------------------------------------------------------------
# Building with the real Arena
# ---------------------------------------------------------------------------


def build(**overrides):
    """Run the registered factory and Arena's builder; return (arena environment, env cfg)."""
    arena_offline.activate()
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    from wetlab_arena.environments.pour_agar_plates_environment import (
        PourAgarPlatesEnvironment,
        PourAgarPlatesEnvironmentCfg,
    )

    arena_env = PourAgarPlatesEnvironment().build(PourAgarPlatesEnvironmentCfg(**overrides))
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=2, solve_relations=False, device="cpu"))
    env_cfg, _ = builder.build_env_cfg()
    arena_env.scene.validate_simulation_cfg(env_cfg.sim)  # the check Arena runs before creating the environment
    return arena_env, env_cfg


@pytest.fixture(scope="module")
def six_plates():
    return build()


def runtime_cfg_of(env_cfg):
    return env_cfg.events.reset_liquids.params["runtime_cfg"]


def test_environment_is_registered_under_its_name():
    arena_offline.activate()
    from isaaclab_arena.assets.registries import EnvironmentRegistry

    import wetlab_arena.environments.pour_agar_plates_environment  # noqa: F401

    assert EnvironmentRegistry().is_registered("pour_agar_plates")


def test_cli_flags_are_generated_from_the_config():
    arena_offline.activate()
    import argparse

    from isaaclab_arena.cli.dataclass_cli import add_dataclass_cli_args, dataclass_from_cli

    from wetlab_arena.environments.pour_agar_plates_environment import PourAgarPlatesEnvironmentCfg

    parser = argparse.ArgumentParser()
    add_dataclass_cli_args(parser, PourAgarPlatesEnvironmentCfg)
    args = parser.parse_args(["--protocol", "full_video", "--thermal_time_scale", "4", "--privileged_observations"])
    cfg = dataclass_from_cli(PourAgarPlatesEnvironmentCfg, args)
    assert (cfg.protocol, cfg.thermal_time_scale, cfg.privileged_observations) == ("full_video", 4.0, True)
    assert cfg.embodiment == "gr1_pink" and cfg.bench_height_m is None


def test_smoke_experiment_file_is_accepted_by_arena():
    """Arena's experiment loader resolves the environment by name and types every field of the YAML."""
    arena_offline.activate()
    from pathlib import Path

    from isaaclab_arena.evaluation.arena_experiment_config_loader import build_arena_experiment_cfg
    from isaaclab_arena.hydra.untyped_experiment import read_untyped_experiment

    from wetlab_arena.environments.pour_agar_plates_environment import PourAgarPlatesEnvironmentCfg

    path = Path(__file__).parents[1] / "experiments" / "pour_agar_plates_smoke.yaml"
    experiment = build_arena_experiment_cfg(read_untyped_experiment(str(path), []), device="cpu")
    run = experiment.runs["pour_agar_plates_idle"]
    assert isinstance(run.environment, PourAgarPlatesEnvironmentCfg)
    assert (run.environment.embodiment, run.environment.protocol) == ("gr1_pink", "six_plates")
    assert run.environment_builder.num_envs == 4


def test_builder_composes_the_six_plate_environment(six_plates):
    _, env_cfg = six_plates
    assert env_cfg.sim.dt == pytest.approx(1.0 / 240.0)
    assert env_cfg.sim.dt * env_cfg.decimation == pytest.approx(CONTROL_DT)
    assert env_cfg.episode_length_s == 300.0
    assert set(vars(env_cfg.terminations)) == {
        "agar_gelled_in_flask",
        "excessive_spill",
        "labware_dropped",
        "time_out",
        "success",
    }
    assert "wetlab" in vars(env_cfg.episode_recorders)
    scene = vars(env_cfg.scene)
    for name in ("robot", "lab_bench", "alcohol_lamp", "media_flask", "antibiotic_flask"):
        assert name in scene
    assert sum(name.startswith("dish_base_") for name in scene) == 6
    assert sum(name.startswith("dish_lid_") for name in scene) == 6
    assert [c.name for c in env_cfg.task_progress.success_criteria] == [
        "plain_plates",
        "additive_mixed_in",
        "additive_plates",
        "bench_finished",
    ]
    assert "antibiotic" in env_cfg.task_description


def test_every_term_shares_one_runtime_configuration(six_plates):
    """Isaac Lab deep-copies term parameters; the liquids must still be simulated once, not once per term."""
    _, env_cfg = six_plates
    shared = runtime_cfg_of(env_cfg)
    for name in ("agar_gelled_in_flask", "excessive_spill", "labware_dropped"):
        assert getattr(env_cfg.terminations, name).params["runtime_cfg"] is shared
    assert env_cfg.episode_recorders.wetlab.params["runtime_cfg"] is shared


def test_labware_starts_where_the_scoring_expects_it(six_plates):
    """Initial poses in the scene config agree with the bench layout the liquid model was tested on."""
    _, env_cfg = six_plates
    from wetlab_arena.layout import BenchLayout, dish_starts

    cfg = runtime_cfg_of(env_cfg)
    layout = BenchLayout()
    flame = cfg.flame_xyz
    origin = (flame[0] - layout.flame_xy[0], flame[1] - layout.flame_xy[1], cfg.bench_top_z)
    bases, lids = dish_starts(cfg.spec, layout)
    for start in (*bases, *lids):
        position = getattr(env_cfg.scene, start.name).init_state.pos
        assert position == pytest.approx(tuple(o + p for o, p in zip(origin, start.position)))
    assert env_cfg.scene.lab_bench.init_state.pos == pytest.approx(origin)
    # Every dish starts above the bench top and the stacks do not interpenetrate.
    heights = sorted(getattr(env_cfg.scene, s.name).init_state.pos[2] for s in bases if s.stack == 0)
    assert heights[0] > cfg.bench_top_z
    assert all(b - a >= cfg.spec.dish.stack_pitch_m for a, b in zip(heights, heights[1:]))


@pytest.mark.parametrize(
    "overrides, plates",
    [
        ({"protocol": "full_video"}, 24),
        ({"privileged_observations": True}, 6),
        ({"embodiment": "gr1_joint", "thermal_time_scale": 4.0, "enable_cameras": True}, 6),
        ({"embodiment": "no_embodiment", "labware_gravity": False}, 6),
    ],
)
def test_builder_composes_the_variants(overrides, plates):
    # Only GR1 embodiments are composed here: Arena fetches the Franka and DROID robot files from
    # NVIDIA's asset server while building, which needs a simulator installation.
    _, env_cfg = build(**overrides)
    assert len(runtime_cfg_of(env_cfg).base_names) == plates
    if overrides.get("privileged_observations"):
        terms = vars(env_cfg.observations.wetlab_state)
        assert {"flask_temperature_c", "flask_volume_ml", "plate_volume_ml", "plate_coverage", "plate_lidded"} <= set(terms)
    gravity_off = env_cfg.scene.dish_lid_00.spawn.rigid_props.disable_gravity
    assert gravity_off is (not overrides.get("labware_gravity", True))
    if "thermal_time_scale" in overrides:
        assert runtime_cfg_of(env_cfg).spec.protocol.thermal_time_scale == 4.0


# ---------------------------------------------------------------------------
# A stand-in environment that only knows rigid-body poses
# ---------------------------------------------------------------------------


class FakeAsset:
    """The parts of an Isaac Lab rigid object that the liquid runtime touches."""

    def __init__(self, num_envs: int):
        self.data = SimpleNamespace(body_mass=torch.full((num_envs, 1), 0.1), body_inertia=torch.full((num_envs, 1, 9), 1.0e-4))
        self.mass_writes = 0

    def set_masses_index(self, masses, body_ids, env_ids):
        assert masses.shape == self.data.body_mass.shape and body_ids.dtype == env_ids.dtype == torch.int32
        self.data.body_mass = masses.clone()
        self.mass_writes += 1

    def set_inertias_index(self, inertias, body_ids, env_ids):
        assert inertias.shape == self.data.body_inertia.shape
        self.data.body_inertia = inertias.clone()


class FakeEnv:
    """Replays bench-frame poses as world-frame poses, the way ``env.arena_world`` reports them."""

    def __init__(self, env_cfg, origins: torch.Tensor):
        self.cfg = SimpleNamespace(seed=0)
        self.runtime_cfg = runtime_cfg_of(env_cfg)
        cfg = self.runtime_cfg
        self.num_envs, self.device = origins.shape[0], "cpu"
        self.step_dt = env_cfg.sim.dt * env_cfg.decimation
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        names = [cfg.flask_name, cfg.additive_name, *cfg.base_names, *cfg.lid_names]
        self.scene = SimpleNamespace(
            env_origins=origins,
            env_regex_ns="/World/envs/env_.*",
            rigid_objects={name: FakeAsset(self.num_envs) for name in names},
        )
        from wetlab_arena.layout import BenchLayout

        layout = BenchLayout()
        self.bench_origin = torch.tensor(
            [cfg.flame_xyz[0] - layout.flame_xy[0], cfg.flame_xyz[1] - layout.flame_xy[1], cfg.bench_top_z]
        )
        self.poses: dict[str, torch.Tensor] = {}
        self.velocities: dict[str, torch.Tensor] = {}
        self.arena_world = SimpleNamespace(
            get_pose_w=lambda name: self.poses[name], get_root_linear_velocity_w=lambda name: self.velocities[name]
        )

    def show(self, frames: list) -> None:
        """Set each environment's bodies from one bench-frame ``SceneState`` per environment."""
        cfg = self.runtime_cfg

        def pose(position, quaternion):
            world = torch.stack(position) + self.bench_origin + self.scene.env_origins
            return torch.cat([world, torch.stack(quaternion)], dim=-1)

        self.poses[cfg.flask_name] = pose([f.flask_pos[0] for f in frames], [f.flask_quat[0] for f in frames])
        self.poses[cfg.additive_name] = pose([f.additive_pos[0] for f in frames], [f.additive_quat[0] for f in frames])
        self.velocities[cfg.flask_name] = torch.stack([f.flask_lin_vel[0] for f in frames])
        self.velocities[cfg.additive_name] = torch.zeros(self.num_envs, 3)
        for i, (base, lid) in enumerate(zip(cfg.base_names, cfg.lid_names)):
            self.poses[base] = pose([f.base_pos[0, i] for f in frames], [f.base_quat[0, i] for f in frames])
            self.poses[lid] = pose([f.lid_pos[0, i] for f in frames], [f.lid_quat[0, i] for f in frames])
            self.velocities[base] = torch.stack([f.base_lin_vel[0, i] for f in frames])
            self.velocities[lid] = torch.zeros(self.num_envs, 3)

    def advance_clock(self) -> None:
        self.common_step_counter += 1
        self.episode_length_buf += 1


def record_reference(spec):
    """Bench-frame scene states of the scripted reference protocol at the environment's control rate."""
    from wetlab_arena.physics.puppet import record_reference as record

    return record(spec, dt=CONTROL_DT, initial_temperature_c=START_TEMPERATURE_C)


@pytest.fixture(scope="module")
def replay(six_plates):
    return run_replay(six_plates[1])


def run_replay(env_cfg):
    """Environment 0 replays the reference protocol; environment 1 leaves the bench untouched."""
    arena_offline.activate()
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker

    from wetlab_arena.tasks.liquid_runtime import LiquidRuntime

    env = FakeEnv(env_cfg, origins=torch.tensor([[0.0, 0.0, 0.0], [30.0, -60.0, 0.0]]))
    cfg = env.runtime_cfg
    cfg.update_visuals = False  # the render meshes exist only in a simulator
    frames, reference_metrics = record_reference(cfg.spec)

    progress = env_cfg.task_progress
    tracker = ProgressTracker(
        progress.success_criteria,
        num_envs=env.num_envs,
        device=env.device,
        env=env,
        subtasks_are_sequential=progress.subtasks_are_sequential,
        desired_subtask_success_state=progress.desired_subtask_success_state,
        tracked_events=progress.tracked_events,
    )
    failures = {
        name: getattr(env_cfg.terminations, name) for name in ("agar_gelled_in_flask", "excessive_spill", "labware_dropped")
    }
    env.show([frames[0], frames[0]])
    env_cfg.events.reset_liquids.func(env, torch.arange(env.num_envs), **env_cfg.events.reset_liquids.params)
    runtime = LiquidRuntime.get(env, cfg)
    # Start from the reference's agar temperature so the two runs can be compared exactly.
    runtime.sim.flask_temp[:] = START_TEMPERATURE_C
    scores, failed, success_step = [], torch.zeros(env.num_envs, dtype=torch.bool), None
    for step, frame in enumerate(frames):
        env.show([frame, frames[0]])
        env.advance_clock()
        for term in failures.values():
            failed |= term.func(env, **term.params)
        tracker.step(env, step_index=env.episode_length_buf)
        scores.append([state.overall_score for state in tracker.get_state()])
        if success_step is None and bool(tracker.is_complete()[0]):
            success_step = step
    recorder = env_cfg.episode_recorders.wetlab
    metrics = [recorder.func(env, env_id, **recorder.params) for env_id in range(env.num_envs)]
    return SimpleNamespace(
        env=env, tracker=tracker, runtime=runtime, scores=scores, failed=failed, metrics=metrics,
        reference_metrics=reference_metrics, success_step=success_step, num_steps=len(frames),
    )  # fmt: skip


def test_reference_run_succeeds_in_arena_terms(replay):
    assert replay.tracker.is_complete().tolist() == [True, False]
    assert not replay.failed.any()
    assert replay.scores[-1][0] == pytest.approx(1.0)
    assert replay.scores[-1][1] == 0.0


def test_score_only_ever_increases_and_passes_through_every_milestone(replay):
    trace = [row[0] for row in replay.scores]
    assert all(b >= a - 1e-9 for a, b in zip(trace, trace[1:]))
    # 3 plain plates, 2 antibiotic milestones, 3 antibiotic plates, 1 final check.
    assert len({round(score, 6) for score in trace}) == 10


def test_milestones_fire_in_protocol_order(replay):
    events = replay.tracker.get_events()[0]
    order = [(event.criteria_name, event.predicate_index) for event in events]
    assert order == [
        ("plain_plates", 0),
        ("plain_plates", 1),
        ("plain_plates", 2),
        ("additive_mixed_in", 0),
        ("additive_mixed_in", 1),
        ("additive_plates", 0),
        ("additive_plates", 1),
        ("additive_plates", 2),
        ("bench_finished", 0),
    ]
    assert [event.step for event in events] == sorted(event.step for event in events)
    assert events[0].predicate_name == "valid_plates_at_least(kind='plain', count=1)"
    assert replay.tracker.get_events()[1] == []


def test_success_needs_the_finished_bench_to_hold(replay):
    """Success comes a second after the last plate is acceptable, not the instant it is."""
    events = replay.tracker.get_events()[0]
    last_plate, finished = events[-2].step, events[-1].step
    assert finished - last_plate >= 14
    assert replay.success_step is not None and replay.success_step < replay.num_steps - 1


def test_one_pour_event_per_plate(replay):
    pours = [o for o in replay.tracker.get_tracked_event_occurrences()[0] if o.name == "pour"]
    assert len(pours) == 6
    assert replay.tracker.get_tracked_event_occurrences()[1] == []


def test_runtime_reproduces_the_reference_liquid_state(replay):
    """Going through world-frame poses, env origins and the runtime changes nothing about the liquids."""
    ours, reference = replay.metrics[0], replay.reference_metrics
    assert ours["task_complete"] and reference["task_complete"]
    assert ours["valid_plain_plates"] == 3 and ours["valid_additive_plates"] == 3
    assert ours["plate_volume_ml"] == pytest.approx(reference["plate_volume_ml"], abs=0.01)
    assert ours["plate_coverage"] == pytest.approx(reference["plate_coverage"], abs=0.002)
    assert ours["total_spill_ml"] == pytest.approx(reference["total_spill_ml"], abs=0.01)


def test_untouched_bench_scores_nothing(replay):
    idle = replay.metrics[1]
    assert not idle["task_complete"]
    assert idle["valid_plain_plates"] == idle["valid_additive_plates"] == 0
    assert idle["flask_remaining_ml"] == pytest.approx(150.0, abs=0.01)
    assert all(volume == 0.0 for volume in idle["plate_volume_ml"])


def test_episode_record_is_json(replay):
    record = json.loads(json.dumps(replay.metrics[0]))
    assert len(record["plate_volume_ml"]) == 6 and "plate_checks" in record


def test_liquid_mass_is_written_to_the_rigid_bodies(replay):
    env, sim, cfg = replay.env, replay.runtime.sim, replay.env.runtime_cfg
    masses = sim.masses()
    flask = env.scene.rigid_objects[cfg.flask_name]
    assert flask.data.body_mass[:, 0] == pytest.approx(masses["flask"], abs=cfg.flask_mass_step_kg)
    assert flask.data.body_mass[0, 0] < flask.data.body_mass[1, 0]  # the poured-from flask is lighter
    for index, name in enumerate(cfg.base_names):
        dish = env.scene.rigid_objects[name]
        assert dish.data.body_mass[:, 0] == pytest.approx(masses["dish_base"][:, index], abs=cfg.dish_mass_step_kg)
    # Mass is only rewritten when it has changed by a meaningful amount, not on every step.
    assert flask.mass_writes < replay.num_steps / 4


def test_reset_restores_one_environment_only(replay):
    env, runtime = replay.env, replay.runtime
    before = runtime.sim.dish_volume.clone()
    runtime.reset(torch.tensor([0]))
    assert runtime.sim.dish_volume[0].sum() == 0.0
    assert torch.equal(runtime.sim.dish_volume[1], before[1])
    assert runtime.sim.flask_volume[0] == pytest.approx(150.0e-6)
    flask = env.scene.rigid_objects[env.runtime_cfg.flask_name]
    assert flask.data.body_mass[0, 0] == pytest.approx(float(runtime.sim.masses()["flask"][0]))


def test_dropped_labware_is_a_failure(six_plates):
    arena_offline.activate()
    _, env_cfg = six_plates
    env = FakeEnv(env_cfg, origins=torch.zeros(2, 3))
    env.runtime_cfg.update_visuals = False
    frames, _ = record_reference(env.runtime_cfg.spec)
    term = env_cfg.terminations.labware_dropped
    env.show([frames[0], frames[0]])
    env.advance_clock()
    assert term.func(env, **term.params).tolist() == [False, False]
    lid = env.runtime_cfg.lid_names[2]
    env.poses[lid][1, 2] -= 0.5  # a lid in environment 1 falls to the floor
    env.advance_clock()
    assert term.func(env, **term.params).tolist() == [False, True]
