"""Connects the liquid model to a running Arena environment.

One ``LiquidRuntime`` lives on each environment instance. Any consumer (a success predicate,
a failure term, an observation, a recorder) calls ``LiquidRuntime.get(env, cfg).update()``;
the liquids advance at most once per control step, the same pattern Arena uses for task
progress. Module-level imports are limited to torch so the bridge logic can be tested with a
stand-in environment outside Isaac Sim.
"""

from __future__ import annotations

import warnings
import torch

from wetlab_arena.physics.liquid_sim import LiquidSim, SceneState
from wetlab_arena.spec import ML, WetlabSpec

_ENV_ATTRIBUTE = "_wetlab_liquid_runtime"


class LiquidRuntimeCfg:
    """What the runtime needs to find the labware in the scene.

    Deliberately not a dataclass, and it copies as itself. Isaac Lab's ``configclass`` deep-copies the
    ``params`` of every manager term and assigns to the fields of any dataclass it finds inside them,
    which raises on the frozen specification. As a plain object this configuration passes through
    untouched, and every term of the task shares the one instance.
    """

    def __init__(
        self,
        spec: WetlabSpec,
        flask_name: str,
        additive_name: str,
        base_names: list[str],
        lid_names: list[str],
        bench_top_z: float,
        flame_xyz: tuple[float, float, float],
        max_substep_s: float = 0.01,
        update_masses: bool = True,
        update_visuals: bool = True,
        flask_mass_step_kg: float = 0.0005,
        dish_mass_step_kg: float = 0.0002,
        drop_margin_m: float = 0.15,
    ):
        """
        Args:
            spec: The specification the liquids are simulated and scored against.
            flask_name: Scene name of the flask holding the agar.
            additive_name: Scene name of the vessel holding the antibiotic.
            base_names: Scene names of the dish bases, plain plates first.
            lid_names: Scene names of the dish lids, in the same order.
            bench_top_z: Height of the bench top in the environment frame [m].
            flame_xyz: Flame position in the environment frame [m].
            max_substep_s: Longest liquid integration step [s]; control steps are subdivided to stay below it.
            update_masses: Write the liquid's mass back onto the rigid bodies.
            update_visuals: Rescale the liquid render meshes.
            flask_mass_step_kg: Smallest flask mass change worth writing to the simulator.
            dish_mass_step_kg: Smallest dish mass change worth writing to the simulator.
            drop_margin_m: A body this far below the bench top counts as dropped.
        """
        self.spec = spec
        self.flask_name = flask_name
        self.additive_name = additive_name
        self.base_names = list(base_names)
        self.lid_names = list(lid_names)
        self.bench_top_z = bench_top_z
        self.flame_xyz = tuple(flame_xyz)
        self.max_substep_s = max_substep_s
        self.update_masses = update_masses
        self.update_visuals = update_visuals
        self.flask_mass_step_kg = flask_mass_step_kg
        self.dish_mass_step_kg = dish_mass_step_kg
        self.drop_margin_m = drop_margin_m

    def __copy__(self) -> LiquidRuntimeCfg:
        return self

    def __deepcopy__(self, memo: dict) -> LiquidRuntimeCfg:
        return self

    def __repr__(self) -> str:
        return f"LiquidRuntimeCfg(flask={self.flask_name!r}, plates={len(self.base_names)})"


def _as_torch(array) -> torch.Tensor:
    """Isaac Lab 3 returns warp-backed proxy arrays; accept those, raw warp arrays and tensors."""
    if isinstance(array, torch.Tensor):
        return array
    if hasattr(array, "torch"):
        return array.torch
    import warp as wp

    return wp.to_torch(array)


class LiquidRuntime:
    """Per-environment liquid state, advanced from the simulator's rigid-body poses."""

    def __init__(self, env, cfg: LiquidRuntimeCfg):
        self.env = env
        self.cfg = cfg
        seed = getattr(env.cfg, "seed", None)
        self.sim = LiquidSim(cfg.spec, num_envs=env.num_envs, device=env.device, seed=int(seed) if seed is not None else 0)
        self._last_step = int(env.common_step_counter)
        self._previous: SceneState | None = None
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self._written_mass: dict[str, torch.Tensor] = {}
        self._default_mass: dict[str, torch.Tensor] = {}
        self._default_inertia: dict[str, torch.Tensor] = {}
        self._visuals = None
        self._visuals_failed = False
        self.last_state: SceneState | None = None

    @classmethod
    def get(cls, env, cfg: LiquidRuntimeCfg) -> LiquidRuntime:
        """Return the environment's runtime, creating it on first use."""
        runtime = getattr(env, _ENV_ATTRIBUTE, None)
        if runtime is None:
            runtime = cls(env, cfg)
            setattr(env, _ENV_ATTRIBUTE, runtime)
        return runtime

    # -- reading the simulator --------------------------------------------------------------

    def read_state(self) -> SceneState:
        """Snapshot the poses and velocities the liquid model needs."""
        world, cfg = self.env.arena_world, self.cfg
        origins = self.env.scene.env_origins

        def pose(name: str) -> torch.Tensor:
            return world.get_pose_w(name).clone()

        flask, additive = pose(cfg.flask_name), pose(cfg.additive_name)
        bases = torch.stack([pose(name) for name in cfg.base_names], dim=1)
        lids = torch.stack([pose(name) for name in cfg.lid_names], dim=1)
        base_velocity = torch.stack([world.get_root_linear_velocity_w(name).clone() for name in cfg.base_names], dim=1)
        flame = origins + torch.tensor(cfg.flame_xyz, device=origins.device, dtype=origins.dtype)
        return SceneState(
            flask_pos=flask[:, :3],
            flask_quat=flask[:, 3:],
            flask_lin_vel=world.get_root_linear_velocity_w(cfg.flask_name).clone(),
            additive_pos=additive[:, :3],
            additive_quat=additive[:, 3:],
            base_pos=bases[..., :3],
            base_quat=bases[..., 3:],
            base_lin_vel=base_velocity,
            lid_pos=lids[..., :3],
            lid_quat=lids[..., 3:],
            flame_pos=flame,
            bench_z=origins[:, 2] + cfg.bench_top_z,
        )

    # -- stepping ---------------------------------------------------------------------------

    def update(self) -> LiquidSim:
        """Advance the liquids if the environment has stepped since the last call."""
        step = int(self.env.common_step_counter)
        if step == self._last_step:
            return self.sim
        state = self.read_state()
        previous = self._previous
        if previous is not None and bool(self._fresh.any()):
            # An environment that has just been reset must not interpolate from its old episode.
            merged = {}
            for name, current in vars(state).items():
                mask = self._fresh.view(-1, *([1] * (current.dim() - 1)))
                merged[name] = torch.where(mask, current, getattr(previous, name))
            previous = SceneState(**merged)
        self.sim.advance(previous, state, float(self.env.step_dt), self.cfg.max_substep_s)
        self._previous = state
        self.last_state = state
        self._fresh[:] = False
        self._last_step = step
        if self.cfg.update_masses:
            self._apply_masses()
        if self.cfg.update_visuals:
            self._apply_visuals()
        return self.sim

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """Start a new episode's liquids for ``env_ids``."""
        if env_ids is None:
            env_ids = torch.arange(self.env.num_envs, device=self.env.device)
        env_ids = torch.as_tensor(env_ids, device=self.env.device).long().reshape(-1)
        self.sim.reset(env_ids)
        self._fresh[env_ids] = True
        if self.cfg.update_masses:
            self._apply_masses(force=True)
        if self.cfg.update_visuals:
            self._apply_visuals()

    def dropped(self) -> torch.Tensor:
        """Whether any piece of labware has fallen well below the bench, (E,)."""
        state = self.last_state
        if state is None:
            return torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        floor = (state.bench_z - self.cfg.drop_margin_m).unsqueeze(-1)
        return (
            (state.flask_pos[:, 2:3] < floor).squeeze(-1)
            | (state.additive_pos[:, 2:3] < floor).squeeze(-1)
            | (state.base_pos[..., 2] < floor).any(dim=-1)
            | (state.lid_pos[..., 2] < floor).any(dim=-1)
        )

    # -- writing back to the simulator ------------------------------------------------------

    def _apply_masses(self, force: bool = False) -> None:
        """Make the rigid bodies as heavy as the liquid they currently carry."""
        masses = self.sim.masses()
        cfg = self.cfg
        self._write_mass(cfg.flask_name, masses["flask"], cfg.flask_mass_step_kg, force)
        self._write_mass(cfg.additive_name, masses["additive"], cfg.dish_mass_step_kg, force)
        for index, name in enumerate(cfg.base_names):
            self._write_mass(name, masses["dish_base"][:, index], cfg.dish_mass_step_kg, force)

    def _write_mass(self, name: str, mass: torch.Tensor, step_kg: float, force: bool) -> None:
        written = self._written_mass.get(name)
        if not force and written is not None and float((mass - written).abs().max()) < step_kg:
            return
        asset = self.env.scene.rigid_objects[name]
        if name not in self._default_mass:
            self._default_mass[name] = _as_torch(asset.data.body_mass).clone()
            self._default_inertia[name] = _as_torch(asset.data.body_inertia).clone()
        device = self._default_mass[name].device
        env_ids = torch.arange(self.env.num_envs, device=device, dtype=torch.int32)
        body_ids = torch.zeros(1, device=device, dtype=torch.int32)
        new_mass = mass.to(device=device, dtype=self._default_mass[name].dtype).unsqueeze(-1)
        asset.set_masses_index(masses=new_mass, body_ids=body_ids, env_ids=env_ids)
        # Scale inertia with mass, as Arena's own mass variation does. The centre of mass is not moved.
        ratio = new_mass / self._default_mass[name][:, :1].clamp(min=1.0e-9)
        asset.set_inertias_index(
            inertias=self._default_inertia[name][:, :1] * ratio.unsqueeze(-1), body_ids=body_ids, env_ids=env_ids
        )
        self._written_mass[name] = mass.clone()

    def _apply_visuals(self) -> None:
        if self._visuals_failed:
            return
        try:
            if self._visuals is None:
                self._visuals = LiquidVisuals(self.env, self.cfg)
            self._visuals.update(self.sim)
        except Exception as error:  # noqa: BLE001 - rendering must never break scoring
            self._visuals_failed = True
            warnings.warn(f"Liquid visuals disabled; scoring is unaffected. Cause: {error!r}")


class LiquidVisuals:
    """Rescales the liquid render meshes inside the labware to match the liquid model.

    The dish's ``agar`` disc grows to the wetted footprint and the film depth; the flask's
    ``liquid`` mesh is squashed to the remaining volume. The pour stream itself is not drawn.
    """

    def __init__(self, env, cfg: LiquidRuntimeCfg):
        from isaaclab.sim.views import FrameView

        namespace = env.scene.env_regex_ns
        self._dish_views = [FrameView(f"{namespace}/{name}/agar", device=env.device) for name in cfg.base_names]
        self._flask_view = FrameView(f"{namespace}/{cfg.flask_name}/liquid", device=env.device)
        self._additive_view = FrameView(f"{namespace}/{cfg.additive_name}/liquid", device=env.device)
        self._spec = cfg.spec

    @staticmethod
    def _set_scales(view, scales: torch.Tensor) -> None:
        import warp as wp

        with view.xform_local_space_writer() as writer:
            writer.set_scales(wp.from_torch(scales.contiguous().float(), dtype=wp.vec3f))

    def update(self, sim: LiquidSim) -> None:
        dish, protocol = self._spec.dish, self._spec.protocol
        radius = dish.inner_radius_m * 0.995 * torch.sqrt(sim.coverage.clamp(min=1.0e-8))
        depth = (sim.dish_volume / (dish.inner_area_m2 * sim.coverage.clamp(min=1.0e-3))).clamp(min=1.0e-4)
        for index, view in enumerate(self._dish_views):
            self._set_scales(view, torch.stack([radius[:, index], radius[:, index], depth[:, index]], dim=-1))
        ones = torch.ones_like(sim.flask_volume)
        flask_level = (sim.flask_volume / (protocol.agar_volume_ml * ML)).clamp(1.0e-3, 2.0)
        self._set_scales(self._flask_view, torch.stack([ones, ones, flask_level], dim=-1))
        additive_level = (sim.additive_volume / (protocol.additive_volume_ml * ML)).clamp(1.0e-3, 2.0)
        self._set_scales(self._additive_view, torch.stack([ones, ones, additive_level], dim=-1))
