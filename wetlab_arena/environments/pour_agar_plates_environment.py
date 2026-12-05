"""Arena environment: a robot at a lab bench with two stacks of Petri dishes, molten agar and an antibiotic.

Run it with any Arena runner once this package is installed as an Arena plugin, for example::

    python isaaclab_arena/evaluation/policy_runner.py --viz kit --policy_type zero_action \\
        --num_steps 200 pour_agar_plates --embodiment gr1_pink

or, without installing the plugin, by adding
``--external_environment_class_path wetlab_arena.environments.pour_agar_plates_environment.PourAgarPlatesEnvironment``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory

from wetlab_arena.environments.placements import DEFAULT_PLACEMENT, PLACEMENTS
from wetlab_arena.layout import BenchLayout, dish_starts
from wetlab_arena.spec import FULL_VIDEO_PROTOCOL, ProtocolSpec, WetlabSpec

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

PROTOCOLS = {"six_plates": ProtocolSpec(), "full_video": FULL_VIDEO_PROTOCOL}
DEFAULT_EPISODE_LENGTH_S = {"six_plates": 300.0, "full_video": 1200.0}



@dataclass
class PourAgarPlatesEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the agar-plate pouring environment."""

    embodiment: str = "gr1_pink"
    """Registered embodiment, or ``no_embodiment`` for a bench without a robot.

    The stack-lift technique from the video needs two hands.
    """
    protocol: str = "six_plates"
    """``six_plates`` (3 plain + 3 antibiotic from 150 mL) or ``full_video`` (12 + 12 from 500 mL)."""
    episode_length_s: float | None = None
    thermal_time_scale: float = 1.0
    """Speed-up of cooling and gelation. 1.0 is real time."""
    privileged_observations: bool = False
    """Expose ground-truth liquid state as the ``wetlab_state`` observation group."""
    liquid_visuals: bool = True
    """Rescale the agar render meshes to follow the liquid model."""
    physics_dt: float = 1.0 / 240.0
    """Physics step [s]. Light, thin-walled dishes stack more reliably than at Arena's default 1/120."""
    control_rate_hz: float = 15.0
    """Control rate. 15 Hz is Arena's default."""
    labware_gravity: bool = True
    """Turn off only to replay scripted labware poses (tests, renders). Never for evaluation."""
    robot_height_m: float | None = None
    bench_height_m: float | None = None
    bench_distance_m: float | None = None
    teleop_device: str | None = None

    def __post_init__(self) -> None:
        assert self.protocol in PROTOCOLS, f"Unknown protocol '{self.protocol}'; choose from {sorted(PROTOCOLS)}."
        assert self.thermal_time_scale > 0.0


@register_environment
class PourAgarPlatesEnvironment(ArenaEnvironmentFactory[PourAgarPlatesEnvironmentCfg]):

    name: str = "pour_agar_plates"
    tags = ("wetlab", "bimanual", "liquid")

    def build(self, cfg: PourAgarPlatesEnvironmentCfg) -> IsaacLabArenaEnvironment:
        """Build the environment from its typed configuration."""
        import isaaclab.sim as sim_utils

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.assets.object_utils import RIGID_BODY_PROPS_MEDIUM_PRECISION
        from isaaclab_arena.embodiments.no_embodiment import NoEmbodiment
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.utils.pose import Pose

        from wetlab_arena.assets.generate_usd import ensure_assets, media_flask_filename
        from wetlab_arena.tasks.liquid_runtime import LiquidRuntimeCfg
        from wetlab_arena.tasks.pour_agar_plates_task import PourAgarPlatesTask

        spec = WetlabSpec(protocol=replace(PROTOCOLS[cfg.protocol], thermal_time_scale=cfg.thermal_time_scale))
        layout = BenchLayout()
        # The assets are generated from the spec, so they can never disagree with the scoring.
        usd_dir = ensure_assets(spec, layout, weightless=not cfg.labware_gravity)

        # -- where the robot and the bench are ------------------------------------------------
        has_robot = cfg.embodiment != NoEmbodiment.registry_name
        key = next((k for k in PLACEMENTS if cfg.embodiment.startswith(k)), None)
        if key is None and not has_robot:
            key = DEFAULT_PLACEMENT
        if key is None:
            print(
                f"WARNING: no bench placement is defined for embodiment '{cfg.embodiment}'; using the"
                f" '{DEFAULT_PLACEMENT}' placement. Set robot_height_m, bench_height_m and bench_distance_m."
            )
            key = DEFAULT_PLACEMENT
        (robot_x, robot_y, robot_z), (bench_x, bench_y, bench_z) = PLACEMENTS[key]
        robot_z = cfg.robot_height_m if cfg.robot_height_m is not None else robot_z
        bench_z = cfg.bench_height_m if cfg.bench_height_m is not None else bench_z
        bench_x = cfg.bench_distance_m if cfg.bench_distance_m is not None else bench_x

        def on_bench(position: tuple[float, float, float]) -> Pose:
            """Bench-frame position to an upright environment-frame pose."""
            return Pose(position_xyz=(bench_x + position[0], bench_y + position[1], bench_z + position[2]))

        if has_robot:
            embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(enable_cameras=cfg.enable_cameras)
            embodiment.set_initial_pose(Pose(position_xyz=(robot_x, robot_y, robot_z)))
        else:
            embodiment = NoEmbodiment()

        # -- labware --------------------------------------------------------------------------
        # One velocity iteration, not the preset's 32: Isaac Sim 6.2 solves with TGS, and with 32 the
        # stacks of 8 g dishes gain energy and fly apart within one control step (measured on PhysX,
        # GPU: lids 0.6 m up after 67 ms; with 1 or 0 they settle and stay seated).
        rigid_props = RIGID_BODY_PROPS_MEDIUM_PRECISION.replace(
            disable_gravity=not cfg.labware_gravity, solver_velocity_iteration_count=1
        )
        # Tight contact offsets so lids seat on their bases instead of floating on the contact margin.
        # For the dishes the offset is also kept below the 0.9 mm thickness of a lid's top: at 1 mm a
        # twelve-high stack slid 23 mm in 10 s, at 0.3 mm 2.6 mm (same run conditions).
        thin_wall = {
            "rigid_props": rigid_props,
            "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.0003, rest_offset=0.0),
        }
        vessel = {
            "rigid_props": rigid_props,
            "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
        }

        def rigid(name: str, usd_file: str, position: tuple[float, float, float], addon: dict) -> Object:
            return Object(
                name=name,
                usd_path=str(usd_dir / usd_file),
                object_type=ObjectType.RIGID,
                initial_pose=on_bench(position),
                spawn_cfg_addon=addon,
            )

        clearance = layout.settle_clearance_m
        base_starts, lid_starts = dish_starts(spec, layout)
        bases = [rigid(s.name, "dish_base.usda", s.position, thin_wall) for s in base_starts]
        lids = [rigid(s.name, "dish_lid.usda", s.position, thin_wall) for s in lid_starts]
        flask = rigid(
            "media_flask",
            media_flask_filename(spec.flask, spec.protocol.agar_volume_ml),
            (*layout.flask_xy, clearance),
            vessel,
        )
        additive = rigid(
            "antibiotic_flask",
            media_flask_filename(spec.additive_vessel, spec.protocol.additive_volume_ml),
            (*layout.additive_vessel_xy, clearance),
            vessel,
        )
        bench = Object(
            name="lab_bench",
            usd_path=str(usd_dir / "lab_bench.usda"),
            object_type=ObjectType.BASE,
            initial_pose=on_bench((0.0, 0.0, 0.0)),
        )
        lamp = Object(
            name="alcohol_lamp",
            usd_path=str(usd_dir / "alcohol_lamp.usda"),
            object_type=ObjectType.BASE,
            initial_pose=on_bench((*layout.flame_xy, 0.0)),
        )
        ground_plane = self.asset_registry.get_asset_by_name("ground_plane")()
        light = self.asset_registry.get_asset_by_name("light")()
        scene = Scene(assets=[ground_plane, light, bench, lamp, flask, additive, *bases, *lids])

        # -- task -----------------------------------------------------------------------------
        runtime_cfg = LiquidRuntimeCfg(
            spec=spec,
            flask_name=flask.name,
            additive_name=additive.name,
            base_names=[b.name for b in bases],
            lid_names=[lid.name for lid in lids],
            bench_top_z=bench_z,
            flame_xyz=(bench_x + layout.flame_xy[0], bench_y + layout.flame_xy[1], bench_z),
            update_visuals=cfg.liquid_visuals,
        )
        task = PourAgarPlatesTask(
            runtime_cfg,
            episode_length_s=cfg.episode_length_s or DEFAULT_EPISODE_LENGTH_S[cfg.protocol],
            privileged_observations=cfg.privileged_observations,
            completion_hold_steps=max(1, round(cfg.control_rate_hz)),
            viewer_lookat=(bench_x + 0.25, bench_y, bench_z),
        )

        physics_dt, decimation = cfg.physics_dt, max(1, round(1.0 / (cfg.physics_dt * cfg.control_rate_hz)))

        def set_rates(env_cfg):
            env_cfg.sim.dt = physics_dt
            env_cfg.decimation = decimation
            return env_cfg

        teleop_device = None
        if cfg.teleop_device is not None:
            teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)()

        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=set_rates,
        )
