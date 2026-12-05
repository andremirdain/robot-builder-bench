"""A kinematic stand-in for the simulator: bodies move on scripted paths, with no robot.

It exists for two reasons. It lets the scoring logic be tested without Isaac Sim, and its
``run_reference_protocol`` is a privileged scripted solution showing that the task as scored
is achievable with the stack-lift technique from the video. It says nothing about whether a
particular robot can reach or grasp anything.

Nothing here detects collisions, so the reference paths are laid out to be collision-free by
construction: lids lift straight up, upright vessels travel above the bench clutter, and a tilted
vessel is raised as far as it needs to stay above what is under it. The first version did none of
this and drove the flask through the bench top, which only showed once the paths were replayed
in a physics engine.
"""

from __future__ import annotations

import math

import torch

from wetlab_arena.layout import BenchLayout, dish_starts
from wetlab_arena.physics.liquid_sim import LiquidSim, SceneState
from wetlab_arena.spec import GRAVITY_M_S2, ML, WetlabSpec


def quat_from_axis_angle(axis: tuple[float, float, float], angle: float) -> torch.Tensor:
    """Unit quaternion (x, y, z, w) for a rotation of ``angle`` about ``axis``."""
    axis_t = torch.tensor(axis, dtype=torch.float32)
    axis_t = axis_t / axis_t.norm().clamp(min=1.0e-9)
    return torch.cat([axis_t * math.sin(0.5 * angle), torch.tensor([math.cos(0.5 * angle)])])


def tilted_vessel_pose(
    lip_target: torch.Tensor, tilt: float, toward: tuple[float, float], height: float, mouth_radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose of an upright-origin vessel tilted by ``tilt`` towards ``toward`` with its lip at ``lip_target``."""
    u = torch.tensor([toward[0], toward[1], 0.0])
    u = u / u.norm()
    up = torch.tensor([0.0, 0.0, 1.0])
    axis = math.cos(tilt) * up + math.sin(tilt) * u
    down_in_plane = math.cos(tilt) * u - math.sin(tilt) * up
    position = lip_target - axis * height - down_in_plane * mouth_radius
    quat = quat_from_axis_angle((-float(u[1]), float(u[0]), 0.0), tilt)
    return position, quat


CLEARANCE_M = 0.01  # scripted vessels stay at least this far above whatever is under them
CARRY_HEIGHT_M = 0.10  # upright vessels travel with their base this high: above the vial and the lamp
TILT_RATE_RAD_S = math.radians(120.0)
UPRIGHT = (0.0, 0.0, 0.0, 1.0)


def lowest_point_offset(outer_profile, tilt: float) -> float:
    """Height of a tilted vessel's lowest point relative to its origin, the centre of its base.

    The ring of the body at axial position ``z`` with radius ``r`` reaches down to ``z*cos(tilt) - r*sin(tilt)``.
    """
    return min(z * math.cos(tilt) - r * math.sin(tilt) for z, r in outer_profile)


def radius_at(outer_profile, z: float) -> float:
    """Outer radius of a vessel at axial position ``z``, between the knots of its profile."""
    for (z0, r0), (z1, r1) in zip(outer_profile, outer_profile[1:]):
        if z0 <= z <= z1:
            return r0 + (r1 - r0) * (z - z0) / max(z1 - z0, 1.0e-9)
    return outer_profile[-1][1] if z > outer_profile[-1][0] else outer_profile[0][1]


def clear_vessel_pose(
    lip_target: torch.Tensor,
    tilt: float,
    toward: tuple[float, float],
    vessel,
    floor_z: float = 0.0,
    clearance: float = CLEARANCE_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``tilted_vessel_pose``, raised as far as needed for the whole vessel to stay above ``floor_z``."""
    position, quat = tilted_vessel_pose(lip_target, tilt, toward, vessel.height_m, vessel.neck_inner_radius_m)
    lowest = float(position[2]) + lowest_point_offset(vessel.outer_profile(), tilt)
    return position + torch.tensor([0.0, 0.0, max(0.0, floor_z + clearance - lowest)]), quat


class KinematicBench:
    """One environment's worth of scripted rigid bodies driving a ``LiquidSim``."""

    def __init__(
        self,
        spec: WetlabSpec | None = None,
        layout: BenchLayout | None = None,
        dt: float = 0.02,
        seed: int = 0,
        initial_temperature_c: float | None = None,
        substep: bool = False,
    ):
        self.substep = substep
        self._prev_state = None
        self.spec = spec or WetlabSpec()
        self.layout = layout or BenchLayout()
        self.dt = dt
        self.sim = LiquidSim(self.spec, num_envs=1, seed=seed)
        if initial_temperature_c is not None:
            self.sim.flask_temp[:] = initial_temperature_c
        bases, lids = dish_starts(self.spec, BenchLayout(settle_clearance_m=0.0, **self._layout_xy()))
        self.stack_of = [b.stack for b in bases]
        self.level_of = [b.level for b in bases]
        self.base_pos = torch.tensor([b.position for b in bases], dtype=torch.float32)
        self.lid_pos = torch.tensor([b.position for b in lids], dtype=torch.float32)
        n = len(bases)
        identity = torch.tensor([0.0, 0.0, 0.0, 1.0])
        self.base_quat = identity.repeat(n, 1)
        self.lid_quat = identity.repeat(n, 1)
        self.flask_home = torch.tensor([*self.layout.flask_xy, 0.0])
        self.additive_home = torch.tensor([*self.layout.additive_vessel_xy, 0.0])
        self.flask_pos, self.flask_quat = self.flask_home.clone(), identity.clone()
        self.additive_pos, self.additive_quat = self.additive_home.clone(), identity.clone()
        self.flame_pos = torch.tensor([*self.layout.flame_xy, 0.0])
        self._prev_flask_pos = self.flask_pos.clone()
        self._prev_base_pos = self.base_pos.clone()
        # (lip target, tilt, direction) while the flask is held tilted; None while it is upright.
        self._flask_hold: tuple[torch.Tensor, float, tuple[float, float]] | None = None

    def _layout_xy(self) -> dict:
        keys = ("bench_size", "plain_stack_xy", "additive_stack_xy", "flask_xy", "additive_vessel_xy", "flame_xy")
        return {key: getattr(self.layout, key) for key in keys}

    # -- stepping ---------------------------------------------------------------------------

    def scene_state(self) -> SceneState:
        """A snapshot: cloned, because the motion primitives move the dishes in place."""
        return SceneState(
            flask_pos=self.flask_pos.clone().unsqueeze(0),
            flask_quat=self.flask_quat.clone().unsqueeze(0),
            flask_lin_vel=((self.flask_pos - self._prev_flask_pos) / self.dt).unsqueeze(0),
            additive_pos=self.additive_pos.clone().unsqueeze(0),
            additive_quat=self.additive_quat.clone().unsqueeze(0),
            base_pos=self.base_pos.clone().unsqueeze(0),
            base_quat=self.base_quat.clone().unsqueeze(0),
            base_lin_vel=((self.base_pos - self._prev_base_pos) / self.dt).unsqueeze(0),
            lid_pos=self.lid_pos.clone().unsqueeze(0),
            lid_quat=self.lid_quat.clone().unsqueeze(0),
            flame_pos=self.flame_pos.clone().unsqueeze(0),
            bench_z=torch.zeros(1),
        )

    def tick(self, steps: int = 1) -> None:
        for _ in range(steps):
            state = self.scene_state()
            if self.substep:
                self.sim.advance(self._prev_state, state, self.dt)
            else:
                self.sim.step(state, self.dt)
            self._prev_state = state
            self._prev_flask_pos = self.flask_pos.clone()
            self._prev_base_pos = self.base_pos.clone()

    def wait(self, seconds: float) -> None:
        self.tick(max(1, round(seconds / self.dt)))

    # -- motion primitives ------------------------------------------------------------------

    def _carried_with_lid(self, plate: int) -> tuple[list[int], list[int]]:
        """Bases and lids that move when plate ``plate``'s lid is lifted with everything stacked on it."""
        above = [i for i in range(len(self.stack_of)) if self.stack_of[i] == self.stack_of[plate] and self.level_of[i] > self.level_of[plate]]
        return above, [plate, *above]

    def move_lid_stack(self, plate: int, delta: tuple[float, float, float], seconds: float = 0.4) -> None:
        """Translate plate ``plate``'s lid, and the dishes stacked on it, by ``delta``."""
        bases, lids = self._carried_with_lid(plate)
        steps = max(1, round(seconds / self.dt))
        increment = torch.tensor(delta) / steps
        for _ in range(steps):
            self.base_pos[bases] += increment
            self.lid_pos[lids] += increment
            self.tick()

    def move_flask_to(self, position: torch.Tensor, seconds: float = 0.6) -> None:
        steps = max(1, round(seconds / self.dt))
        start = self.flask_pos.clone()
        for i in range(1, steps + 1):
            self.flask_pos = start + (position - start) * (i / steps)
            self.tick()

    def carry_flask_to(self, position: torch.Tensor, seconds: float = 0.6) -> None:
        """Move the upright flask to ``position``: straight up, across at carry height, straight down."""
        self._upright_flask()
        if float((position[:2] - self.flask_pos[:2]).norm()) > 1.0e-3:
            height = max(CARRY_HEIGHT_M, float(position[2]), float(self.flask_pos[2]))
            if float(self.flask_pos[2]) < height - 1.0e-6:
                self.move_flask_to(torch.tensor([float(self.flask_pos[0]), float(self.flask_pos[1]), height]), 0.3)
            self.move_flask_to(torch.tensor([float(position[0]), float(position[1]), height]), seconds)
        if float((position - self.flask_pos).norm()) > 1.0e-6:
            self.move_flask_to(position, 0.3)

    def _set_flask(self, lip_target: torch.Tensor, tilt: float, toward: tuple[float, float]) -> None:
        self.flask_pos, self.flask_quat = clear_vessel_pose(lip_target, tilt, toward, self.spec.flask)
        self._flask_hold = (lip_target.clone(), tilt, toward)

    def _move_held_flask(self, lip_target: torch.Tensor, tilt: float, seconds: float) -> None:
        """Move the tilted flask's lip and tilt together, keeping all of it above the bench."""
        start_lip, start_tilt, toward = self._flask_hold
        steps = max(1, round(seconds / self.dt))
        for i in range(1, steps + 1):
            f = i / steps
            self._set_flask(start_lip + (lip_target - start_lip) * f, start_tilt + (tilt - start_tilt) * f, toward)
            self.tick()

    def _upright_flask(self) -> None:
        """Stand a tilted flask back up where it is held."""
        if self._flask_hold is not None:
            lip, tilt, _ = self._flask_hold
            if tilt > 0.0:
                self._move_held_flask(lip, 0.0, tilt / TILT_RATE_RAD_S)
            self._flask_hold = None
        self.flask_quat = torch.tensor(UPRIGHT)

    def _dry_tilt(self, limit: float = math.radians(85.0), margin: float = math.radians(8.0)) -> float:
        """The steepest tilt up to ``limit`` that is still ``margin`` short of pouring."""
        tilt = limit
        while tilt > 0.0:
            flow, _ = self.sim.flask_vessel.outflow(
                torch.tensor([tilt + margin]), self.sim.flask_volume, self.spec.agar.discharge_coefficient
            )
            if float(flow[0]) <= 0.0:
                return tilt
            tilt -= math.radians(2.5)
        return 0.0

    def _pour_targets(
        self, plate: int, toward: tuple[float, float], lip_height_m: float, lip_setback_m: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the lip pours into plate ``plate``, and where it waits clear of the stack beforehand."""
        flask, dish = self.spec.flask, self.spec.dish
        u = torch.tensor([toward[0], toward[1], 0.0])
        u = u / u.norm()
        lip_target = self.base_pos[plate] + torch.tensor([0.0, 0.0, dish.base_height_m + lip_height_m]) - u * lip_setback_m
        retreat = dish.lid_outer_radius_m + 2.0 * flask.outer_profile()[-1][1] + 0.03 - lip_setback_m
        return lip_target, lip_target - u * retreat

    def stage_flask(
        self, plate: int, toward: tuple[float, float] = (1.0, 0.0), lip_height_m: float = 0.03, lip_setback_m: float = 0.015
    ) -> None:
        """Hold the flask beside plate ``plate``'s stack, tilted as far as it goes without pouring."""
        _, staging = self._pour_targets(plate, toward, lip_height_m, lip_setback_m)
        if self._flask_hold is not None and self._flask_hold[2] != toward:
            self._upright_flask()
        if self._flask_hold is None:
            upright, _ = clear_vessel_pose(staging, 0.0, toward, self.spec.flask)
            self.carry_flask_to(upright)
            self._flask_hold = (staging.clone(), 0.0, toward)
        held_lip, held_tilt, _ = self._flask_hold
        tilt = self._dry_tilt()
        seconds = max(abs(tilt - held_tilt) / TILT_RATE_RAD_S, float((staging - held_lip).norm()) / 0.3, self.dt)
        self._move_held_flask(staging, tilt, seconds)

    def pour_from_stage(
        self,
        plate: int,
        target_ml: float,
        lip_height_m: float = 0.03,
        lip_setback_m: float = 0.015,
        target_flow_ml_s: float = 4.0,
        timeout_s: float = 40.0,
    ) -> None:
        """Slide the staged flask in over plate ``plate``, pour with volume feedback, slide back out."""
        _, dry_tilt, toward = self._flask_hold
        lip_target, staging = self._pour_targets(plate, toward, lip_height_m, lip_setback_m)
        self._move_held_flask(lip_target, dry_tilt, 0.4)
        tilt, returning = dry_tilt, False
        for _ in range(round(timeout_s / self.dt)):
            flow = float(self.sim.flow_rate[0]) / ML
            volume = float(self.sim.dish_volume[0, plate]) / ML
            if not returning and volume + 0.10 * flow >= target_ml:
                returning = True
            if returning:
                tilt = max(dry_tilt, tilt - math.radians(150.0) * self.dt)
            elif flow < target_flow_ml_s:
                # Once agar runs, creep: near horizontal a degree of tilt changes the flow by several mL/s.
                tilt = min(math.radians(175.0), tilt + math.radians(3.0 if flow > 0.0 else 40.0) * self.dt)
            elif flow > 1.6 * target_flow_ml_s:
                tilt = max(dry_tilt, tilt - math.radians(6.0) * self.dt)
            self._set_flask(lip_target, tilt, toward)
            self.tick()
            if returning and tilt == dry_tilt:
                break
        if tilt > dry_tilt:  # timed out: stop pouring before leaving the plate
            self._move_held_flask(lip_target, dry_tilt, (tilt - dry_tilt) / math.radians(150.0))
        self._move_held_flask(staging, dry_tilt, 0.4)

    def pour_into(
        self,
        plate: int,
        target_ml: float,
        toward: tuple[float, float] = (1.0, 0.0),
        lip_height_m: float = 0.03,
        lip_setback_m: float = 0.015,
        target_flow_ml_s: float = 4.0,
        timeout_s: float = 40.0,
    ) -> None:
        """Tilt the flask over plate ``plate`` with volume feedback until it holds ``target_ml``.

        The flask comes from the near side of the bench and pours away from it. It is left tilted
        beside the stack, ready for the next plate; ``return_flask`` stands it up and takes it home.
        """
        self.stage_flask(plate, toward, lip_height_m, lip_setback_m)
        self.pour_from_stage(plate, target_ml, lip_height_m, lip_setback_m, target_flow_ml_s, timeout_s)

    def return_flask(self) -> None:
        self.carry_flask_to(self.flask_home)
        self.wait(0.2)

    def _carry_additive_to(self, position: torch.Tensor, seconds: float = 0.5) -> None:
        """Move the upright vial to ``position``: straight up, across, straight down."""
        self.additive_quat = torch.tensor(UPRIGHT)
        height = max(float(position[2]), float(self.additive_pos[2]))
        waypoints = (
            (torch.tensor([float(self.additive_pos[0]), float(self.additive_pos[1]), height]), 0.4),
            (torch.tensor([float(position[0]), float(position[1]), height]), seconds),
            (position.clone(), 0.4),
        )
        for waypoint, duration in waypoints:
            start = self.additive_pos.clone()
            if float((waypoint - start).norm()) < 1.0e-6:
                continue
            steps = max(1, round(duration / self.dt))
            for i in range(1, steps + 1):
                self.additive_pos = start + (waypoint - start) * (i / steps)
                self.tick()

    def add_additive(self, toward: tuple[float, float] = (1.0, 0.0), lip_height_m: float = 0.012) -> None:
        """Empty the additive vessel into the flask, aiming the stream at the middle of the neck.

        The vial is carried over above the level of the flask's mouth and never dips below it.
        """
        vessel, flask, agar = self.spec.additive_vessel, self.spec.flask, self.spec.agar
        u = torch.tensor([toward[0], toward[1], 0.0])
        mouth = self.flask_pos + torch.tensor([0.0, 0.0, flask.height_m])
        above_mouth = mouth + torch.tensor([0.0, 0.0, lip_height_m])
        floor = float(mouth[2])

        def pose(tilt: float) -> tuple[torch.Tensor, torch.Tensor]:
            nominal, _ = tilted_vessel_pose(above_mouth, tilt, toward, vessel.height_m, vessel.neck_inner_radius_m)
            raised = float(clear_vessel_pose(above_mouth, tilt, toward, vessel, floor, 0.008)[0][2] - nominal[2])
            fall_time = math.sqrt(2.0 * (lip_height_m + raised) / GRAVITY_M_S2)
            _, speed = self.sim.additive_vessel.outflow(torch.tensor([tilt]), self.sim.additive_volume, agar.discharge_coefficient)
            travel = float(speed[0]) * agar.stream_velocity_coefficient * fall_time * max(0.0, math.sin(tilt))
            return clear_vessel_pose(above_mouth - u * travel, tilt, toward, vessel, floor, 0.008)

        self._carry_additive_to(pose(0.0)[0])
        tilt = 0.0
        for _ in range(round(30.0 / self.dt)):
            if float(self.sim.additive_volume[0]) / ML < 0.02:
                break
            tilt = min(math.radians(170.0), tilt + math.radians(40.0) * self.dt)
            self.additive_pos, self.additive_quat = pose(tilt)
            self.tick()
        while tilt > 0.0:
            tilt = max(0.0, tilt - math.radians(150.0) * self.dt)
            self.additive_pos, self.additive_quat = pose(tilt)
            self.tick()
        self._carry_additive_to(self.additive_home)

    def swirl_flask(self, seconds: float = 6.0, radius_m: float = 0.02, frequency_hz: float = 2.0) -> None:
        centre = self.flask_pos.clone()
        for i in range(round(seconds / self.dt)):
            phase = 2.0 * math.pi * frequency_hz * i * self.dt
            self.flask_pos = centre + radius_m * torch.tensor([math.cos(phase) - 1.0, math.sin(phase), 0.0])
            self.tick()
        self.flask_pos = centre
        self.wait(0.3)

    def swirl_dish(self, plate: int, tilt_deg: float = 6.0, seconds: float = 4.0, frequency_hz: float = 0.5) -> None:
        """Tilt plate ``plate`` so the downhill direction sweeps around, as when spreading a short pour."""
        for i in range(round(seconds / self.dt)):
            phase = 2.0 * math.pi * frequency_hz * i * self.dt
            self.base_quat[plate] = quat_from_axis_angle((math.cos(phase), math.sin(phase), 0.0), math.radians(tilt_deg))
            self.tick()
        self.base_quat[plate] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        self.tick()

    # -- the reference solution -------------------------------------------------------------

    def lid_lift_for(self, plate: int, lip_height_m: float = 0.03, lip_setback_m: float = 0.015) -> float:
        """How far plate ``plate``'s lid has to rise for the staged flask's neck to pass under it."""
        flask, dish = self.spec.flask, self.spec.dish
        _, dry_tilt, toward = self._flask_hold
        lip_target, _ = self._pour_targets(plate, toward, lip_height_m, lip_setback_m)
        profile, top = flask.outer_profile(), 0.0
        for tilt in (dry_tilt, math.radians(90.0), math.radians(120.0)):
            position, _ = clear_vessel_pose(lip_target, tilt, toward, flask)
            for z in (flask.height_m, flask.height_m - 0.04):  # the stretch of neck that ends up under the lid
                top = max(top, float(position[2]) + z * math.cos(tilt) + radius_at(profile, z) * math.sin(tilt))
        return top - float(self.base_pos[plate, 2]) - dish.lid_seat_offset_m + 0.02

    def pour_plate_with_stack_lift(self, plate: int, target_ml: float, lift_m: float | None = None) -> None:
        """Bring the flask up beside the stack, lift the lid and everything on it, pour underneath, set it back."""
        self.stage_flask(plate)
        rise = self.lid_lift_for(plate) if lift_m is None else lift_m
        seconds = max(0.4, rise / 0.25)
        self.move_lid_stack(plate, (0.0, 0.0, rise), seconds)
        self.pour_from_stage(plate, target_ml)
        self.move_lid_stack(plate, (0.0, 0.0, -rise), seconds)

    def run_reference_protocol(self, target_ml: float | None = None) -> dict:
        """Plain plates, then additive and swirl, then additive plates, then put the flask down."""
        protocol = self.spec.protocol
        target = protocol.target_fill_ml + 1.0 if target_ml is None else target_ml
        plates = sorted(range(len(self.stack_of)), key=lambda i: (self.stack_of[i], self.level_of[i]))
        for plate in (p for p in plates if self.stack_of[p] == 0):
            self.pour_plate_with_stack_lift(plate, target)
        self.return_flask()
        self.add_additive()
        self.move_flask_to(self.flask_home + torch.tensor([0.0, 0.0, 0.05]), 0.3)
        self.swirl_flask()
        for plate in (p for p in plates if self.stack_of[p] == 1):
            self.pour_plate_with_stack_lift(plate, target)
        self.return_flask()
        # The last puddle needs a few seconds to reach its footprint.
        self.wait(8.0)
        return self.sim.episode_metrics(0)


class RecordingBench(KinematicBench):
    """A scripted bench that keeps every scene state it steps through, for replaying elsewhere."""

    def __init__(self, *args, **kwargs):
        self.frames: list[SceneState] = []
        super().__init__(*args, **kwargs)

    def tick(self, steps: int = 1) -> None:
        for _ in range(steps):
            super().tick(1)
            self.frames.append(self._prev_state)


def record_reference(
    spec: WetlabSpec | None = None, dt: float = 1.0 / 15.0, initial_temperature_c: float | None = None
) -> tuple[list[SceneState], dict]:
    """Bench-frame scene states of the scripted reference protocol, one per control step, and its metrics."""
    bench = RecordingBench(spec=spec, dt=dt, substep=True, initial_temperature_c=initial_temperature_c)
    metrics = bench.run_reference_protocol()
    return bench.frames, metrics
