"""Checks that need Isaac Sim. Run them inside the simulator image on an NVIDIA GPU::

    cd /opt/arena && python -m pytest /workspace/wetlab-arena/tests/test_in_simulator.py -sv

STATUS: executed on 2026-12-05 with Isaac Sim 6.2.0 (pip), PhysX on the GPU, NVIDIA GB10 (aarch64).
The six-plate stacks, the mass and render-mesh write-back and the scripted reference pass. The
twelve-high stacks stay up and seated (1.5 mm drift, 3.2 mm sink) but one dish is still moving after
10 s, so that test fails. The robot scene passed in two runs; in four others the process died with a
segmentation fault inside Isaac Lab's ``enable_extension`` while it created the robot's IK controller.

Everything the other two test files cannot reach is concentrated here, and each test names the open
question it closes:

1. Does the scene spawn, and do stacks of light thin-walled dishes stay put in PhysX?
2. Do liquid mass writes and render-mesh updates work against real simulator objects?
3. Does the full scoring path (simulator poses -> liquid model -> Arena progress tracker) reach
   success when labware is driven along the scripted reference, and stay at zero when nothing moves?

None of them involves a robot policy. Whether a given embodiment can reach and manipulate the
labware is the benchmark's actual question, not something a smoke test should assert.
"""

from __future__ import annotations

import importlib.util
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(importlib.util.find_spec("isaacsim") is None, reason="needs Isaac Sim (Linux, NVIDIA GPU)")

SETTLE_STEPS = 150  # 10 s at the 15 Hz control rate


def make_env(num_envs: int, **environment_overrides):
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder

    from wetlab_arena.environments.pour_agar_plates_environment import (
        PourAgarPlatesEnvironment,
        PourAgarPlatesEnvironmentCfg,
    )
    from wetlab_arena.tasks.liquid_runtime import LiquidRuntime

    args_cli = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", str(num_envs), "--env_spacing", "3.0"])
    arena_env = PourAgarPlatesEnvironment().build(PourAgarPlatesEnvironmentCfg(**environment_overrides))
    env = ArenaEnvBuilder(arena_env, arena_env_builder_cfg_from_argparse(args_cli)).make_registered().unwrapped
    env.reset()
    runtime = LiquidRuntime.get(env, env.cfg.events.reset_liquids.params["runtime_cfg"])
    return env, runtime


def step_idle(env):
    with torch.inference_mode():
        actions = torch.zeros(env.action_space.shape, device=env.device)
        return env.step(actions)


def run(function) -> bool:
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    def guarded(simulation_app) -> bool:
        try:
            function()
            return True
        except Exception:  # noqa: BLE001 - Isaac Sim swallows assertion output otherwise
            traceback.print_exc()
            return False

    return run_function_with_persistent_simulation_app(guarded)


# -- 1. spawning and stack stability ------------------------------------------------------------


def _stacks_stay_put(protocol: str):
    env, runtime = make_env(num_envs=2, embodiment="no_embodiment", protocol=protocol)
    try:
        start = runtime.read_state()
        for _ in range(SETTLE_STEPS):
            _, _, terminated, truncated, _ = step_idle(env)
            assert not terminated.any() and not truncated.any(), "an untouched bench must not end the episode"
        end, sim, dish = runtime.read_state(), runtime.sim, runtime.cfg.spec.dish
        drift_xy = (end.base_pos - start.base_pos)[..., :2].norm(dim=-1).max().item()
        sink = (start.base_pos - end.base_pos)[..., 2].max().item()
        print(f"[{protocol}] worst base drift {drift_xy * 1e3:.2f} mm, worst sink {sink * 1e3:.2f} mm")
        assert drift_xy < 0.003, "a dish slid sideways while nothing touched it"
        assert sink < 0.004, "a dish sank; the stack is compressing or interpenetrating"
        assert bool(sim.lid_seated.all()), "a lid is not seated on its base after settling"
        assert bool(sim.dish_resting.all()), "a dish is not at rest after 10 s"
        # A lid rests on its base's rim: lid top above base bottom by the base height plus the lid's roof.
        lid_height = (end.lid_pos - end.base_pos)[..., 2]
        assert torch.allclose(lid_height, torch.full_like(lid_height, dish.lid_seat_offset_m), atol=0.0015)
        assert float(sim.flask_tilt.max()) < 0.05 and bool(sim.flask_on_bench.all())
        assert float(sim.total_spill.max()) == 0.0 and float(sim.dish_volume.max()) == 0.0
    finally:
        env.close()


def test_six_plate_stacks_stay_put():
    assert run(lambda: _stacks_stay_put("six_plates"))


def test_twelve_high_stacks_stay_put():
    """The video stacks twelve dishes, 18 cm tall. This is the test most likely to need solver tuning."""
    assert run(lambda: _stacks_stay_put("full_video"))


def _robot_scene_survives_idling():
    env, runtime = make_env(num_envs=2, embodiment="gr1_pink")
    try:
        for _ in range(45):
            step_idle(env)
        sim = runtime.sim
        # Only reported: a zero action is not a neutral command for every action space.
        print("lids seated:", sim.lid_seated.tolist(), "| spill mL:", (sim.total_spill * 1e6).tolist())
        assert env.episode_recorder_manager is not None
    finally:
        env.close()


def test_scene_with_robot_builds_and_steps():
    assert run(_robot_scene_survives_idling)


# -- 2. writing the liquid state back into the simulator ----------------------------------------


def _mass_and_visuals_follow_the_liquid():
    from wetlab_arena.tasks.liquid_runtime import _as_torch

    env, runtime = make_env(num_envs=2, embodiment="no_embodiment")
    try:
        step_idle(env)
        cfg, sim = runtime.cfg, runtime.sim
        flask = env.scene.rigid_objects[cfg.flask_name]
        expected = sim.masses()["flask"]
        assert torch.allclose(_as_torch(flask.data.body_mass)[:, 0].cpu(), expected.cpu(), atol=1.0e-3)
        assert expected[0] > cfg.spec.flask.glass_mass_kg, "the flask should weigh glass plus agar"
        assert not runtime._visuals_failed, "updating the liquid render meshes raised; see the warning above"
        # Put agar into one dish by hand and check both the body mass and the render mesh react.
        # The liquid state was last written inside env.step's inference mode, so edit it there too.
        with torch.inference_mode():
            sim.dish_volume[0, 0] = 20.0e-6
            sim.dish_wet[0, 0] = 1.0
            runtime._apply_masses(force=True)
            runtime._apply_visuals()
        dish = env.scene.rigid_objects[cfg.base_names[0]]
        mass = _as_torch(dish.data.body_mass)[:, 0].cpu()
        assert mass[0] - mass[1] == pytest.approx(0.020 * 1.0, rel=0.1), "20 mL of agar weighs about 20 g"
        assert not runtime._visuals_failed
    finally:
        env.close()


def test_mass_and_visuals_follow_the_liquid():
    assert run(_mass_and_visuals_follow_the_liquid)


# -- 3. the scoring path, driven by scripted labware --------------------------------------------


def _scripted_reference_succeeds():
    """Environment 0 is driven along the reference protocol; environment 1 is left alone.

    Labware is weightless here and gets a pose and a velocity each control step, so it arrives at
    the next reference pose with the reference velocity. That exercises reading poses from PhysX,
    env origins, the liquid runtime, Arena's progress tracker, termination and the episode record.
    """
    from wetlab_arena.layout import BenchLayout
    from wetlab_arena.physics.puppet import record_reference

    env, runtime = make_env(num_envs=2, embodiment="no_embodiment", labware_gravity=False)
    try:
        cfg, layout = runtime.cfg, BenchLayout()
        frames, reference = record_reference(cfg.spec, dt=env.step_dt, initial_temperature_c=52.0)
        runtime.sim.flask_temp[:] = 52.0
        bench = torch.tensor(
            [cfg.flame_xyz[0] - layout.flame_xy[0], cfg.flame_xyz[1] - layout.flame_xy[1], cfg.bench_top_z],
            device=env.device,
        )
        origin = env.scene.env_origins[0] + bench
        only_env_0 = torch.tensor([0], device=env.device, dtype=torch.int32)

        def drive(name, position, quaternion, next_position):
            asset = env.scene.rigid_objects[name]
            pose = torch.cat([position.to(env.device) + origin, quaternion.to(env.device)]).unsqueeze(0)
            velocity = torch.zeros(1, 6, device=env.device)
            velocity[0, :3] = (next_position - position).to(env.device) / env.step_dt
            asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=only_env_0)
            asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=only_env_0)

        succeeded_at = None
        for step in range(1, len(frames)):
            here, there = frames[step - 1], frames[step]
            drive(cfg.flask_name, here.flask_pos[0], there.flask_quat[0], there.flask_pos[0])
            drive(cfg.additive_name, here.additive_pos[0], there.additive_quat[0], there.additive_pos[0])
            for i, (base, lid) in enumerate(zip(cfg.base_names, cfg.lid_names)):
                drive(base, here.base_pos[0, i], there.base_quat[0, i], there.base_pos[0, i])
                drive(lid, here.lid_pos[0, i], there.lid_quat[0, i], there.lid_pos[0, i])
            _, _, terminated, _, extras = step_idle(env)
            if step % 100 == 0:
                print(f"scripted reference: step {step} of {len(frames)}", flush=True)
            if bool(terminated[0]):
                # Any termination ends the loop, but only the success term may count as passing.
                terms = env.termination_manager
                fired = [name for name in terms.active_terms if bool(terms.get_term(name)[0])]
                assert fired == ["success"], f"environment 0 ended at step {step} of {len(frames)} through {fired}, not success"
                succeeded_at = step
                break
        metrics = runtime.sim.episode_metrics(1)
        print("reference:", reference["plate_volume_ml"], "| success at step", succeeded_at, "of", len(frames))
        assert succeeded_at is not None, "the scripted reference did not end the episode"
        assert metrics["valid_plain_plates"] == metrics["valid_additive_plates"] == 0, "the idle bench scored"
    finally:
        env.close()


def test_scripted_reference_succeeds_through_the_real_environment():
    assert run(_scripted_reference_succeeds)
