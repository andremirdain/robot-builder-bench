"""Run the real Arena environment on the Newton physics backend, without Isaac Sim ("kit-less").

Isaac Lab 3.0 runs Newton without Isaac Sim on Linux x86_64 and aarch64, so this works on machines
that cannot run Isaac Sim at all (no RTX GPU, little memory). It creates the actual
``IsaacLabArenaManagerBasedRLEnv`` from the registered factory and steps real rigid-body physics.

    python scripts/run_kitless_newton.py --check idle        # do the stacks stay put?
    python scripts/run_kitless_newton.py --check scripted    # scripted reference through the real env

What this does NOT cover: PhysX (the environment's default backend and the one the contact settings
were chosen for), RTX rendering, cameras, and any robot. Arena's own runners always start Isaac
Sim, which is why this script exists instead of using ``policy_runner.py``.

Packages that only matter with a robot or a GPU (cuRobo, Pink, ONNX Runtime, RSL-RL) are replaced
by mocks when they are not installed; the report lists which ones were.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OPTIONAL_PACKAGES = ("curobo", "pink", "pinocchio", "onnx", "onnxruntime", "rsl_rl", "tensordict")


class _MissingOptionalPackages(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serve a mock for an optional package that is not installed. Real packages always win."""

    def __init__(self):
        self.mocked: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in OPTIONAL_PACKAGES:
            self.mocked.add(top)
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__name__, module.__path__, module.__spec__, module.__loader__ = spec.name, [], spec, self
        return module

    def exec_module(self, module):
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", choices=("idle", "scripted"), default="idle")
    parser.add_argument("--protocol", default="six_plates")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seconds", type=float, default=10.0, help="Simulated time for the idle check.")
    parser.add_argument("--max_steps", type=int, default=None, help="Stop the scripted check early.")
    parser.add_argument("--report", type=Path, default=None, help="Write the results here as JSON.")
    return parser.parse_args()


@contextlib.contextmanager
def kitless_environment(protocol: str, num_envs: int, device: str, labware_gravity: bool):
    """Create the real Arena environment on Newton without Isaac Sim. Yields ``(env, runtime, info)``."""
    finder = _MissingOptionalPackages()
    sys.meta_path.append(finder)  # appended: consulted only after every real finder has failed
    import pxr

    if not hasattr(pxr, "PhysxSchema"):
        # Plain OpenUSD builds lack the PhysX schema that Arena imports for PhysX contact reports.
        pxr.PhysxSchema = MagicMock(name="pxr.PhysxSchema")
        sys.modules["pxr.PhysxSchema"] = pxr.PhysxSchema
        finder.mocked.add("pxr.PhysxSchema")

    import gymnasium as gym

    from isaaclab.app import launch_simulation

    import isaaclab_arena.environments.arena_env_builder as arena_env_builder
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    from wetlab_arena.environments.pour_agar_plates_environment import (
        PourAgarPlatesEnvironment,
        PourAgarPlatesEnvironmentCfg,
    )
    from wetlab_arena.tasks.liquid_runtime import LiquidRuntime

    skipped = []
    if importlib.util.find_spec("isaacsim") is None:
        # Arena applies two process-global Kit settings before every build: RTX ambient light and a
        # PhysX tensor-API flag. Neither exists, or matters, without Kit and PhysX.
        import isaaclab_arena.environments.isaaclab_arena_manager_based_env as arena_env_module
        import isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg as arena_env_cfg_module

        for module in (arena_env_builder, arena_env_module, arena_env_cfg_module):
            module.apply_arena_global_settings = lambda: None
        skipped.append("apply_arena_global_settings (RTX and PhysX-tensor settings, Kit only)")

    environment_cfg = PourAgarPlatesEnvironmentCfg(
        embodiment="no_embodiment", protocol=protocol, labware_gravity=labware_gravity
    )
    arena_env = PourAgarPlatesEnvironment().build(environment_cfg)
    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(
            num_envs=num_envs, env_spacing=3.0, device=device, presets=PhysicsBackend.NEWTON, solve_relations=False
        ),
    )
    name, env_cfg, _ = builder.build_registered()
    info: dict = {
        "protocol": protocol,
        "device": device,
        "num_envs": num_envs,
        "physics": type(env_cfg.sim.physics).__name__,
        "solver": type(env_cfg.sim.physics.solver_cfg).__name__,
        "physics_dt": env_cfg.sim.dt,
        "control_dt": env_cfg.sim.dt * env_cfg.decimation,
    }
    started = time.monotonic()
    with launch_simulation(env_cfg, {"headless": True, "device": device}):
        env = gym.make(name, cfg=env_cfg).unwrapped
        info["env_class"] = type(env).__name__
        info["create_s"] = round(time.monotonic() - started, 1)
        env.reset()
        runtime = LiquidRuntime.get(env, env_cfg.events.reset_liquids.params["runtime_cfg"])
        try:
            yield env, runtime, info
        finally:
            info["mocked_optional_packages"] = sorted(finder.mocked)
            info["skipped_kit_only_calls"] = skipped
            env.close()


def main() -> int:
    args = parse_args()
    scripted = args.check == "scripted"
    report: dict = {"check": args.check}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with kitless_environment(args.protocol, args.num_envs, args.device, labware_gravity=not scripted) as (
            env,
            runtime,
            info,
        ):
            report.update(info)
            ok = (run_scripted if scripted else run_idle)(env, runtime, args, report)
        report.update(info)
    report["wetlab_warnings"] = sorted({str(w.message) for w in caught if "wetlab_arena" in str(w.filename)})
    report["passed"] = bool(ok)
    print(json.dumps(report, indent=2, default=str))
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0 if ok else 1


def step_idle(env):
    import torch

    with torch.inference_mode():
        return env.step(torch.zeros(env.action_space.shape, device=env.device))


def run_idle(env, runtime, args, report) -> bool:
    """Nothing touches the bench: the stacks must stay put and nothing may be scored or failed."""
    import torch

    steps = round(args.seconds / env.step_dt)
    start = runtime.read_state()
    ended_early, wall = False, time.monotonic()
    for _ in range(steps):
        _, _, terminated, truncated, _ = step_idle(env)
        ended_early |= bool(terminated.any() or truncated.any())
    wall = time.monotonic() - wall
    end, sim, dish = runtime.read_state(), runtime.sim, runtime.cfg.spec.dish
    drift = (end.base_pos - start.base_pos)[..., :2].norm(dim=-1).max().item()
    sink = (start.base_pos - end.base_pos)[..., 2].max().item()
    rise = (end.base_pos - start.base_pos)[..., 2].max().item()
    lid_offset = (end.lid_pos - end.base_pos)[..., 2]
    lid_error = (lid_offset - dish.lid_seat_offset_m).abs().max().item()
    report.update(
        steps=steps,
        simulated_s=round(steps * env.step_dt, 2),
        wall_s=round(wall, 1),
        realtime_factor=round(steps * env.step_dt / wall, 3),
        worst_base_drift_mm=round(drift * 1e3, 3),
        worst_base_sink_mm=round(sink * 1e3, 3),
        worst_base_rise_mm=round(rise * 1e3, 3),
        worst_lid_seat_error_mm=round(lid_error * 1e3, 3),
        lids_seated=bool(sim.lid_seated.all()),
        dishes_resting=bool(sim.dish_resting.all()),
        flask_tilt_deg=round(float(torch.rad2deg(sim.flask_tilt.max())), 3),
        flask_on_bench=bool(sim.flask_on_bench.all()),
        total_spill_ml=round(float(sim.total_spill.max()) * 1e6, 3),
        episode_ended_early=ended_early,
        liquid_visuals=("failed" if runtime._visuals_failed else "ok") if runtime.cfg.update_visuals else "off",
        flask_mass_kg=round(float(runtime.sim.masses()["flask"][0]), 4),
    )
    return (
        not ended_early
        and drift < 0.003
        and sink < 0.004
        and rise < 0.004
        and lid_error < 0.0015
        and report["lids_seated"]
        and report["dishes_resting"]
        and report["flask_on_bench"]
        and report["total_spill_ml"] == 0.0
    )


def run_scripted(env, runtime, args, report) -> bool:
    """Drive weightless labware along the scripted reference; the real environment must end the episode on ``success``."""
    import torch

    from wetlab_arena.layout import BenchLayout
    from wetlab_arena.physics.puppet import record_reference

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

    last = len(frames) if args.max_steps is None else min(len(frames), args.max_steps + 1)
    ended_at, ended_by, metrics, wall = None, [], None, time.monotonic()
    for step in range(1, last):
        here, there = frames[step - 1], frames[step]
        drive(cfg.flask_name, here.flask_pos[0], there.flask_quat[0], there.flask_pos[0])
        drive(cfg.additive_name, here.additive_pos[0], there.additive_quat[0], there.additive_pos[0])
        for i, (base, lid) in enumerate(zip(cfg.base_names, cfg.lid_names)):
            drive(base, here.base_pos[0, i], there.base_quat[0, i], there.base_pos[0, i])
            drive(lid, here.lid_pos[0, i], there.lid_quat[0, i], there.lid_pos[0, i])
        # Read the liquid state before a terminating step resets it.
        _, _, terminated, _, _ = step_idle(env)
        if bool(terminated[0]):
            ended_at = step
            manager = env.termination_manager
            ended_by = [name for name in manager.active_terms if bool(manager.get_term(name)[0])]
            break
        metrics = runtime.sim.episode_metrics(0)
    wall = time.monotonic() - wall
    report.update(
        reference_steps=len(frames),
        steps_run=step,
        wall_s=round(wall, 1),
        terminated_at_step=ended_at,
        terminated_by=ended_by,
        reference_plate_volume_ml=reference["plate_volume_ml"],
        last_plate_volume_ml=None if metrics is None else metrics["plate_volume_ml"],
        last_valid_plain_plates=None if metrics is None else metrics["valid_plain_plates"],
        last_valid_additive_plates=None if metrics is None else metrics["valid_additive_plates"],
        last_total_spill_ml=None if metrics is None else metrics["total_spill_ml"],
    )
    protocol = cfg.spec.protocol
    return (
        ended_by == ["success"]
        and metrics is not None
        and metrics["valid_plain_plates"] == protocol.num_plain_plates
        and metrics["valid_additive_plates"] == protocol.num_additive_plates
    )


if __name__ == "__main__":
    raise SystemExit(main())
