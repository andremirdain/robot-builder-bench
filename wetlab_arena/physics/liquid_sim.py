"""Batched reduced-order model of the liquids in the agar-plate task.

``LiquidSim`` owns every non-rigid quantity of the benchmark: how much agar is where, how hot
it is, how far it has spread, how much antibiotic it carries, how long each dish stood open and
how much was spilled. It is driven only by rigid-body poses, so the same code runs inside Isaac
Lab (poses from the simulator) and in plain-Python tests (poses from a script).

It deliberately has no Isaac imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from wetlab_arena.physics.vessel import (
    TiltedVessel,
    ballistic_disc_hits,
    body_axis,
    fall_time_to_height,
    pour_lip,
    quat_rotate,
    quat_rotate_inverse,
    tilt_angle,
)
from wetlab_arena.spec import AGAR_DENSITY_KG_M3, GRAVITY_M_S2, ML, WetlabSpec


@dataclass
class SceneState:
    """Rigid-body state the liquid model needs for one control step. All tensors are world-frame."""

    flask_pos: torch.Tensor  # (E, 3)
    flask_quat: torch.Tensor  # (E, 4) xyzw
    flask_lin_vel: torch.Tensor  # (E, 3)
    additive_pos: torch.Tensor  # (E, 3)
    additive_quat: torch.Tensor  # (E, 4)
    base_pos: torch.Tensor  # (E, N, 3)
    base_quat: torch.Tensor  # (E, N, 4)
    base_lin_vel: torch.Tensor  # (E, N, 3)
    lid_pos: torch.Tensor  # (E, N, 3)
    lid_quat: torch.Tensor  # (E, N, 4)
    flame_pos: torch.Tensor  # (E, 3)
    bench_z: torch.Tensor  # (E,) world height of the bench top


_QUAT_FIELDS = ("flask_quat", "additive_quat", "base_quat", "lid_quat")


def interpolate_state(previous: SceneState, current: SceneState, alpha: float) -> SceneState:
    """Blend two scene states: linear for positions and velocities, normalised-linear for rotations."""
    fields = {}
    for name, end in vars(current).items():
        start = getattr(previous, name)
        if name in _QUAT_FIELDS:
            # Take the short way round: q and -q are the same rotation.
            sign = torch.where((start * end).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
            blended = start * sign * (1.0 - alpha) + end * alpha
            fields[name] = blended / blended.norm(dim=-1, keepdim=True).clamp(min=1.0e-9)
        else:
            fields[name] = start * (1.0 - alpha) + end * alpha
    return SceneState(**fields)


def _cool(temperature: torch.Tensor, dt: float, tau: torch.Tensor | float, ambient: float) -> torch.Tensor:
    """Newtonian cooling towards ambient."""
    return ambient + (temperature - ambient) * torch.exp(-dt / torch.as_tensor(tau, device=temperature.device))


def _sunflower_points(count: int) -> torch.Tensor:
    """Roughly equal-area points on the unit disc, shape (count, 2)."""
    index = torch.arange(count, dtype=torch.float32) + 0.5
    radius = torch.sqrt(index / count)
    angle = index * (math.pi * (3.0 - math.sqrt(5.0)))
    return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], dim=-1)


class LiquidSim:
    """State and update rule for the liquids of ``num_envs`` parallel environments."""

    NUM_SECTORS = 8
    NUM_EXPOSURE_POINTS = 12
    LID_SEAT_RADIAL_TOLERANCE_M = 0.0025
    LID_SEAT_VERTICAL_TOLERANCE_M = 0.0020
    REST_SPEED_M_S = 0.02
    UPRIGHT_TILT_RAD = math.radians(5.0)

    def __init__(self, spec: WetlabSpec, num_envs: int, device: torch.device | str = "cpu", seed: int = 0):
        self.spec = spec
        self.num_envs = num_envs
        self.num_plates = spec.protocol.num_plates
        self.device = torch.device(device)
        self._generator = torch.Generator(device="cpu").manual_seed(seed)

        dish, flask, additive = spec.dish, spec.flask, spec.additive_vessel
        self.flask_vessel = TiltedVessel(flask.inner_profile(), device=self.device)
        self.additive_vessel = TiltedVessel(additive.inner_profile(), device=self.device)
        # The dish interior in the base frame: a cylinder from the inner floor to the rim.
        self.dish_vessel = TiltedVessel(
            ((dish.base_floor_m, dish.inner_radius_m), (dish.base_height_m, dish.inner_radius_m)), device=self.device
        )
        assert spec.protocol.agar_volume_ml * ML < self.flask_vessel.capacity
        assert spec.protocol.additive_volume_ml * ML < self.additive_vessel.capacity

        sector_angle = (torch.arange(self.NUM_SECTORS, dtype=torch.float32) + 0.5) * (2.0 * math.pi / self.NUM_SECTORS)
        self._sector_dir = torch.stack([torch.cos(sector_angle), torch.sin(sector_angle)], dim=-1).to(self.device)
        points = _sunflower_points(self.NUM_EXPOSURE_POINTS) * dish.inner_radius_m
        self._opening_points_b = torch.cat(
            [points, torch.full((self.NUM_EXPOSURE_POINTS, 1), dish.base_height_m)], dim=-1
        ).to(self.device)

        E, N, S = num_envs, self.num_plates, self.NUM_SECTORS
        zeros = lambda *shape: torch.zeros(*shape, device=self.device)  # noqa: E731
        self.time_s = zeros(E)
        self.flask_volume = zeros(E)
        self.flask_temp = zeros(E)
        self.flask_additive = zeros(E)  # effective additive volume still in the flask
        self.flask_mixed = zeros(E)  # 0..1, how well the additive is mixed in
        self.flask_gelled = torch.zeros(E, dtype=torch.bool, device=self.device)
        self.additive_volume = zeros(E)
        self.additive_delivered = zeros(E)  # entered the flask
        self.additive_destroyed = zeros(E)  # entered the flask while it was too hot
        self.additive_spilled = zeros(E)
        self.dish_volume = zeros(E, N)
        self.dish_temp = zeros(E, N)
        self.dish_wet = zeros(E, N, S)
        self.dish_additive = zeros(E, N)
        self.dish_received = zeros(E, N)
        self.dish_pour_temp_sum = zeros(E, N)
        self.dish_received_after_set = zeros(E, N)
        self.dish_spilled = zeros(E, N)
        self.dish_set = torch.zeros(E, N, dtype=torch.bool, device=self.device)
        self.dish_exposure_s = zeros(E, N)
        self.dish_exposure_outside_field_s = zeros(E, N)
        self.spill_bench = zeros(E)
        self.spill_on_lids = zeros(E)
        self.flow_rate = zeros(E)  # last flask outflow, m^3/s
        self.stream_target = torch.full((E,), -1, dtype=torch.long, device=self.device)  # dish index or -1
        self.stream_lip, self.stream_velocity = zeros(E, 3), zeros(E, 3)
        self._prev_flask_vel = zeros(E, 3)
        self._lateral_accel = zeros(E)
        self._has_prev_vel = torch.zeros(E, dtype=torch.bool, device=self.device)
        # Geometry-derived flags from the latest step.
        self.lid_seated = torch.zeros(E, N, dtype=torch.bool, device=self.device)
        self.dish_tilt = zeros(E, N)
        self.dish_resting = torch.zeros(E, N, dtype=torch.bool, device=self.device)
        self.flask_tilt = zeros(E)
        self.flask_on_bench = torch.zeros(E, dtype=torch.bool, device=self.device)
        self.unshielded_fraction = zeros(E, N)
        self.reset()

    # -- reset ------------------------------------------------------------------------------

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Restore the start-of-episode liquid state for ``env_ids`` (all environments if None)."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids.to(self.device).long()
        protocol = self.spec.protocol
        low, high = protocol.initial_temperature_range_c
        sample = torch.rand(len(ids), generator=self._generator).to(self.device)
        self.time_s[ids] = 0.0
        self.flask_volume[ids] = protocol.agar_volume_ml * ML
        self.flask_temp[ids] = low + (high - low) * sample
        self.flask_additive[ids] = 0.0
        self.flask_mixed[ids] = 1.0
        self.flask_gelled[ids] = False
        self.additive_volume[ids] = protocol.additive_volume_ml * ML
        for tensor in (
            self.additive_delivered,
            self.additive_destroyed,
            self.additive_spilled,
            self.dish_volume,
            self.dish_wet,
            self.dish_additive,
            self.dish_received,
            self.dish_pour_temp_sum,
            self.dish_received_after_set,
            self.dish_spilled,
            self.dish_exposure_s,
            self.dish_exposure_outside_field_s,
            self.spill_bench,
            self.spill_on_lids,
            self.flow_rate,
            self._prev_flask_vel,
            self._lateral_accel,
            self.dish_tilt,
            self.flask_tilt,
            self.unshielded_fraction,
        ):
            tensor[ids] = 0.0
        self.dish_temp[ids] = self.spec.agar.ambient_c
        self.dish_set[ids] = False
        self._has_prev_vel[ids] = False
        self.lid_seated[ids] = False
        self.dish_resting[ids] = False
        self.flask_on_bench[ids] = False
        self.stream_target[ids] = -1

    # -- helpers ----------------------------------------------------------------------------

    def _mobility(self, temperature: torch.Tensor) -> torch.Tensor:
        """0 at the gel point, 1 once fully fluid."""
        agar = self.spec.agar
        return ((temperature - agar.gel_point_c) / (agar.fully_fluid_above_c - agar.gel_point_c)).clamp(0.0, 1.0)

    @staticmethod
    def _rim_capture(distance: torch.Tensor, radius: float, stream_radius: torch.Tensor) -> torch.Tensor:
        """Fraction of a stream of radius ``stream_radius`` landing inside a disc of ``radius``."""
        return ((radius - distance + stream_radius) / (2.0 * stream_radius)).clamp(0.0, 1.0)

    def _stream_radius(self, flow: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(flow / (math.pi * speed.clamp(min=0.05))).clamp(0.001, 0.008)

    # -- step -------------------------------------------------------------------------------

    def advance(
        self, previous: SceneState | None, current: SceneState, dt: float, max_substep_s: float = 0.01
    ) -> None:
        """Advance by one control step, sub-stepping along the motion from ``previous`` to ``current``.

        Outflow changes by tens of mL/s per degree near the pouring angle, so integrating once per
        15 Hz control step would be far too coarse. The rigid-body motion within the step is
        approximated by interpolation.
        """
        substeps = max(1, math.ceil(dt / max_substep_s - 1.0e-9))
        for k in range(1, substeps + 1):
            state = current if previous is None or k == substeps else interpolate_state(previous, current, k / substeps)
            self.step(state, dt / substeps)


    def step(self, state: SceneState, dt: float) -> None:
        """Advance all liquids by one control step of ``dt`` seconds."""
        agar, protocol, dish = self.spec.agar, self.spec.protocol, self.spec.dish
        flask, additive = self.spec.flask, self.spec.additive_vessel
        thermal_dt = dt * protocol.thermal_time_scale
        self.time_s += dt

        # 1. Cooling and gelation.
        tau_flask = agar.flask_cooling_tau_ref_s * (
            (self.flask_volume / (agar.flask_cooling_ref_volume_ml * ML)).clamp(min=0.02) ** (1.0 / 3.0)
        )
        self.flask_temp = _cool(self.flask_temp, thermal_dt, tau_flask, agar.ambient_c)
        self.flask_gelled |= (self.flask_temp <= agar.gel_point_c) & (self.flask_volume > 0.0)
        self.dish_temp = _cool(self.dish_temp, thermal_dt, agar.dish_cooling_tau_s, agar.ambient_c)
        self.dish_set |= (self.dish_volume > 0.0) & (self.dish_temp <= agar.gel_point_c)

        # 2. Swirl mixing of the additive, driven by the flask's lateral acceleration.
        mixing = self.spec.mixing
        accel = (state.flask_lin_vel - self._prev_flask_vel) / dt
        lateral = torch.where(self._has_prev_vel, accel[:, :2].norm(dim=-1), torch.zeros_like(self._lateral_accel))
        blend = 1.0 - math.exp(-dt / mixing.acceleration_filter_s)
        self._lateral_accel += (lateral - self._lateral_accel) * blend
        self._prev_flask_vel = state.flask_lin_vel.clone()
        self._has_prev_vel[:] = True
        mix_rate = mixing.rate_per_s * self._lateral_accel / mixing.reference_acceleration_m_s2
        self.flask_mixed += (1.0 - self.flask_mixed) * (1.0 - torch.exp(-mix_rate * dt))

        flask_axis = body_axis(state.flask_quat)
        flask_theta = tilt_angle(flask_axis)
        flask_mouth = state.flask_pos + flask_axis * flask.height_m
        self.flask_tilt = flask_theta
        self.flask_on_bench = (state.flask_pos[:, 2] - state.bench_z).abs() < 0.01

        # 3. Additive vessel -> flask.
        add_axis = body_axis(state.additive_quat)
        add_theta = tilt_angle(add_axis)
        add_flow, add_speed = self.additive_vessel.outflow(add_theta, self.additive_volume, agar.discharge_coefficient)
        add_out = torch.minimum(
            add_flow * dt, (self.additive_volume - self.additive_vessel.hold_volume(add_theta)).clamp(min=0.0)
        )
        add_lip, add_dir = pour_lip(state.additive_pos, add_axis, additive.height_m, additive.neck_inner_radius_m)
        add_vel = add_dir * (add_speed * agar.stream_velocity_coefficient).unsqueeze(-1)
        hit_time, hit_dist = ballistic_disc_hits(
            add_lip, add_vel, flask_mouth.unsqueeze(1), flask_axis.unsqueeze(1), torch.tensor([flask.neck_inner_radius_m])
        )
        hit_time, hit_dist = hit_time[:, 0], hit_dist[:, 0]
        add_stream_radius = self._stream_radius(add_flow, add_speed)
        falling_in = torch.isfinite(hit_time) & (flask_theta < math.radians(60.0))
        add_fraction = self._rim_capture(hit_dist, flask.neck_inner_radius_m, add_stream_radius) * falling_in
        add_in = add_out * torch.nan_to_num(add_fraction, nan=0.0, posinf=0.0)
        too_hot = self.flask_temp > protocol.additive_max_temperature_c
        add_effective = torch.where(too_hot, torch.zeros_like(add_in), add_in)
        new_additive = self.flask_additive + add_effective
        self.flask_mixed = torch.where(
            add_effective > 0.0, self.flask_mixed * self.flask_additive / new_additive.clamp(min=1.0e-12), self.flask_mixed
        )
        self.flask_additive = new_additive
        self.additive_destroyed += add_in - add_effective
        mixed_volume = self.flask_volume + add_in
        self.flask_temp = torch.where(
            add_in > 0.0,
            (self.flask_temp * self.flask_volume + agar.ambient_c * add_in) / mixed_volume.clamp(min=1.0e-12),
            self.flask_temp,
        )
        self.flask_volume = mixed_volume
        self.additive_volume -= add_out
        self.additive_delivered += add_in
        self.additive_spilled += add_out - add_in

        # 4. Flask -> dishes.
        mobility = self._mobility(self.flask_temp)
        coefficient = agar.discharge_coefficient * (0.5 + 0.5 * mobility) * (mobility > 0.0)
        flow, speed = self.flask_vessel.outflow(flask_theta, self.flask_volume, coefficient)
        out = torch.minimum(flow * dt, (self.flask_volume - self.flask_vessel.hold_volume(flask_theta)).clamp(min=0.0))
        out = out * (mobility > 0.0)
        self.flow_rate = out / dt
        lip, direction = pour_lip(state.flask_pos, flask_axis, flask.height_m, flask.neck_inner_radius_m)
        velocity = direction * (speed * agar.stream_velocity_coefficient).unsqueeze(-1) + state.flask_lin_vel
        stream_radius = self._stream_radius(flow, speed)
        self.stream_lip, self.stream_velocity = lip, velocity  # for drawing the stream; nothing is scored from these

        base_axis = body_axis(state.base_quat)
        lid_axis = body_axis(state.lid_quat)
        opening_center = state.base_pos + base_axis * dish.base_height_m
        lid_top_center = state.lid_pos + lid_axis * dish.lid_height_m
        open_time, open_dist = ballistic_disc_hits(lip, velocity, opening_center, base_axis, torch.tensor([dish.inner_radius_m]))
        lid_time, lid_dist = ballistic_disc_hits(lip, velocity, lid_top_center, lid_axis, torch.tensor([dish.lid_outer_radius_m]))
        # A stream only enters an opening from above.
        finite_open = torch.where(torch.isfinite(open_time), open_time, torch.zeros_like(open_time))
        impact_velocity = velocity.unsqueeze(1).expand(-1, self.num_plates, -1).clone()
        impact_velocity[..., 2] -= GRAVITY_M_S2 * finite_open
        from_above = (impact_velocity * base_axis).sum(dim=-1) < 0.0
        inf = torch.full_like(open_time, float("inf"))
        open_valid = torch.isfinite(open_time) & from_above & (open_dist <= dish.inner_radius_m + stream_radius.unsqueeze(-1))
        open_time = torch.where(open_valid, open_time, inf)
        lid_time = torch.where(torch.isfinite(lid_time) & (lid_dist <= dish.lid_outer_radius_m), lid_time, inf)
        bench_time = fall_time_to_height(lip, velocity, state.bench_z)
        first_open, target = open_time.min(dim=1)
        first_lid = lid_time.min(dim=1).values
        in_dish = torch.isfinite(first_open) & (first_open < first_lid) & (first_open <= bench_time + 1.0e-3)
        on_lid = torch.isfinite(first_lid) & (first_lid <= first_open) & (first_lid <= bench_time + 1.0e-3)
        target_dist = open_dist.gather(1, target.unsqueeze(1)).squeeze(1)
        capture = torch.nan_to_num(self._rim_capture(target_dist, dish.inner_radius_m, stream_radius), nan=0.0, posinf=0.0)
        received = out * capture * in_dish
        self.stream_target = torch.where((out > 0.0) & in_dish, target, torch.full_like(target, -1))

        concentration = self.flask_additive / self.flask_volume.clamp(min=1.0e-12)
        carried = out * concentration * self.flask_mixed
        self.flask_additive = (self.flask_additive - carried).clamp(min=0.0)
        self.flask_volume = (self.flask_volume - out).clamp(min=0.0)

        one_hot = torch.zeros_like(self.dish_volume).scatter_(1, target.unsqueeze(1), 1.0)
        delta = one_hot * received.unsqueeze(1)
        new_volume = self.dish_volume + delta
        # Divide by the true volume: clamping it made a first drop smaller than a nanolitre read as
        # near 0 degC, which latched the plate as gelled before the pour had started.
        mixed = (self.dish_temp * self.dish_volume + self.flask_temp.unsqueeze(1) * delta) / torch.where(
            new_volume > 0.0, new_volume, torch.ones_like(new_volume)
        )
        self.dish_temp = torch.where(delta > 0.0, mixed, self.dish_temp)
        self.dish_received_after_set += delta * self.dish_set
        self.dish_volume = new_volume
        self.dish_received += delta
        self.dish_pour_temp_sum += delta * self.flask_temp.unsqueeze(1)
        self.dish_additive += one_hot * (carried * capture * in_dish).unsqueeze(1)
        lid_spill = out * on_lid
        self.spill_on_lids += lid_spill
        self.spill_bench += out - received - lid_spill

        # 5. Film in each dish: overflow when over-tilted, puddle spreading, tilt-driven wetting.
        gravity_b = quat_rotate_inverse(state.base_quat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand_as(state.base_pos))
        downhill = gravity_b[..., :2]
        sin_tilt = downhill.norm(dim=-1)
        downhill_unit = downhill / sin_tilt.clamp(min=1.0e-6).unsqueeze(-1)
        self.dish_tilt = tilt_angle(base_axis)
        liquid = (self.dish_volume > 0.0) & ~self.dish_set
        excess = (self.dish_volume - self.dish_vessel.hold_volume(self.dish_tilt)).clamp(min=0.0) * liquid
        shed = excess * (1.0 - math.exp(-dt / agar.dish_overflow_time_constant_s))
        kept = 1.0 - shed / self.dish_volume.clamp(min=1.0e-12)
        self.dish_additive *= kept
        self.dish_volume -= shed
        self.dish_spilled += shed

        dish_mobility = self._mobility(self.dish_temp)
        wet_before = self.dish_wet
        equilibrium = (self.dish_volume / (agar.puddle_thickness_m * dish.inner_area_m2)).clamp(max=1.0)
        relax = 1.0 - torch.exp(-dt * dish_mobility / agar.spread_time_constant_s)
        wet = wet_before + (equilibrium.unsqueeze(-1) - wet_before).clamp(min=0.0) * (relax * liquid).unsqueeze(-1)
        alignment = (downhill_unit.unsqueeze(-2) * self._sector_dir).sum(dim=-1).clamp(min=0.0) ** 2
        rate = agar.tilt_spread_rate_per_s * sin_tilt.unsqueeze(-1) * alignment * dish_mobility.unsqueeze(-1)
        wet = wet + (1.0 - wet) * (1.0 - torch.exp(-rate * dt)) * liquid.unsqueeze(-1)
        thin_film_cap = (self.dish_volume / (agar.min_film_thickness_m * dish.inner_area_m2)).clamp(max=1.0)
        self.dish_wet = torch.minimum(wet, torch.maximum(thin_film_cap.unsqueeze(-1).expand_as(wet), wet_before))

        # 6. Lid seating and open exposure.
        offset = state.lid_pos.unsqueeze(1) - state.base_pos.unsqueeze(2)  # (E, base, lid, 3)
        offset_b = quat_rotate_inverse(state.base_quat.unsqueeze(2).expand(-1, -1, self.num_plates, -1), offset)
        aligned = (base_axis.unsqueeze(2) * lid_axis.unsqueeze(1)).sum(dim=-1) > math.cos(math.radians(10.0))
        seated = (
            (offset_b[..., :2].norm(dim=-1) < self.LID_SEAT_RADIAL_TOLERANCE_M)
            & ((offset_b[..., 2] - dish.lid_seat_offset_m).abs() < self.LID_SEAT_VERTICAL_TOLERANCE_M)
            & aligned
        )
        self.lid_seated = seated.any(dim=2)

        points_w = state.base_pos.unsqueeze(2) + quat_rotate(
            state.base_quat.unsqueeze(2).expand(-1, -1, self.NUM_EXPOSURE_POINTS, -1),
            self._opening_points_b.expand(self.num_envs, self.num_plates, -1, -1),
        )  # (E, N, M, 3)
        shield_height = self.spec.sterile_field.shield_height_m

        def shielded_by(centers: torch.Tensor, radius: float, exclude_self: bool) -> torch.Tensor:
            delta = centers.unsqueeze(1).unsqueeze(1) - points_w.unsqueeze(3)  # (E, N, M, K, 3)
            covers = (delta[..., :2].norm(dim=-1) < radius) & (delta[..., 2] > -0.002) & (delta[..., 2] < shield_height)
            if exclude_self:
                own = torch.eye(self.num_plates, dtype=torch.bool, device=self.device).view(1, self.num_plates, 1, self.num_plates)
                covers = covers & ~own
            return covers.any(dim=-1)

        shielded = shielded_by(lid_top_center, dish.lid_outer_radius_m, False) | shielded_by(
            state.base_pos, dish.base_outer_radius_m, True
        )
        self.unshielded_fraction = (~shielded).float().mean(dim=-1)
        self.dish_exposure_s += self.unshielded_fraction * dt
        outside = (state.base_pos[..., :2] - state.flame_pos[:, None, :2]).norm(dim=-1) > self.spec.sterile_field.radius_m
        self.dish_exposure_outside_field_s += self.unshielded_fraction * outside * dt

        self.dish_resting = (state.base_lin_vel.norm(dim=-1) < self.REST_SPEED_M_S) & (self.dish_tilt < self.UPRIGHT_TILT_RAD)

    # -- read-outs --------------------------------------------------------------------------

    @property
    def coverage(self) -> torch.Tensor:
        """Wetted fraction of each dish floor, (E, N)."""
        return self.dish_wet.mean(dim=-1)

    @property
    def mean_pour_temperature(self) -> torch.Tensor:
        """Volume-weighted temperature of the agar each dish received, (E, N); NaN-free (0 if empty)."""
        return self.dish_pour_temp_sum / self.dish_received.clamp(min=1.0e-12) * (self.dish_received > 0.0)

    @property
    def relative_concentration(self) -> torch.Tensor:
        """Additive concentration of each dish relative to a correctly dosed plate, (E, N)."""
        fraction = self.dish_additive / self.dish_volume.clamp(min=1.0e-12)
        return fraction / self.spec.protocol.nominal_additive_fraction * (self.dish_volume > 0.0)

    @property
    def total_spill(self) -> torch.Tensor:
        """Agar that ended up anywhere but inside a dish or the flask, (E,) in m^3."""
        return self.spill_bench + self.spill_on_lids + self.dish_spilled.sum(dim=-1)

    @property
    def additive_ready(self) -> torch.Tensor:
        """Additive delivered cool enough, in sufficient quantity, and mixed in, (E,)."""
        protocol = self.spec.protocol
        effective = self.additive_delivered - self.additive_destroyed
        delivered = effective >= protocol.additive_min_delivered_fraction * protocol.additive_volume_ml * ML
        return delivered & (self.flask_mixed >= protocol.additive_min_mixed_fraction)

    def plate_quality(self) -> dict[str, torch.Tensor]:
        """Per-plate acceptance checks, each (E, N) bool."""
        protocol = self.spec.protocol
        fill_low, fill_high = protocol.fill_window_ml
        temp_low, temp_high = protocol.pour_temperature_window_c
        conc_low, conc_high = protocol.additive_relative_concentration_window
        temperature = self.mean_pour_temperature
        concentration = self.relative_concentration
        checks = {
            "fill": (self.dish_volume >= fill_low * ML) & (self.dish_volume <= fill_high * ML),
            "coverage": self.coverage >= protocol.min_coverage,
            "pour_temperature": (temperature >= temp_low) & (temperature <= temp_high),
            "single_layer": self.dish_received_after_set <= 1.0 * ML,
            "exposure": self.dish_exposure_s <= protocol.max_open_exposure_s,
            "lidded": self.lid_seated,
            "resting": self.dish_resting,
        }
        physical = torch.stack(list(checks.values()), dim=0).all(dim=0)
        checks["is_plain"] = concentration <= protocol.plain_max_relative_concentration
        checks["is_additive"] = (concentration >= conc_low) & (concentration <= conc_high)
        checks["valid_plain"] = physical & checks["is_plain"]
        checks["valid_additive"] = physical & checks["is_additive"]
        return checks

    def num_valid_plates(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Count of acceptable plain and additive plates, each (E,)."""
        quality = self.plate_quality()
        return quality["valid_plain"].sum(dim=-1), quality["valid_additive"].sum(dim=-1)

    def task_complete(self) -> torch.Tensor:
        """Every plate acceptable, the right number of each kind, little spilled, flask set down. (E,)"""
        protocol = self.spec.protocol
        plain, with_additive = self.num_valid_plates()
        return (
            (plain >= protocol.num_plain_plates)
            & (with_additive >= protocol.num_additive_plates)
            & (self.total_spill <= protocol.max_total_spill_ml * ML)
            & self.flask_on_bench
            & (self.flask_tilt < math.radians(10.0))
        )

    def masses(self) -> dict[str, torch.Tensor]:
        """Current total mass [kg] of every liquid-carrying body."""
        return {
            "flask": self.spec.flask.glass_mass_kg + AGAR_DENSITY_KG_M3 * self.flask_volume,
            "additive": self.spec.additive_vessel.glass_mass_kg + AGAR_DENSITY_KG_M3 * self.additive_volume,
            "dish_base": self.spec.dish.base_mass_kg + AGAR_DENSITY_KG_M3 * self.dish_volume,
        }

    def episode_metrics(self, env_id: int) -> dict:
        """JSON-serialisable summary of one environment's episode."""
        quality = self.plate_quality()
        plain, with_additive = self.num_valid_plates()
        e = env_id
        to_list = lambda tensor, scale=1.0, digits=3: [round(float(v) * scale, digits) for v in tensor[e]]  # noqa: E731
        return {
            "task_complete": bool(self.task_complete()[e]),
            "valid_plain_plates": int(plain[e]),
            "valid_additive_plates": int(with_additive[e]),
            "total_spill_ml": round(float(self.total_spill[e]) / ML, 3),
            "spill_bench_ml": round(float(self.spill_bench[e]) / ML, 3),
            "spill_on_lids_ml": round(float(self.spill_on_lids[e]) / ML, 3),
            "spill_from_dishes_ml": round(float(self.dish_spilled[e].sum()) / ML, 3),
            "flask_remaining_ml": round(float(self.flask_volume[e]) / ML, 3),
            "flask_temperature_c": round(float(self.flask_temp[e]), 2),
            "flask_gelled": bool(self.flask_gelled[e]),
            "additive_delivered_ml": round(float(self.additive_delivered[e]) / ML, 3),
            "additive_destroyed_by_heat_ml": round(float(self.additive_destroyed[e]) / ML, 3),
            "additive_spilled_ml": round(float(self.additive_spilled[e]) / ML, 3),
            "additive_mixed_fraction": round(float(self.flask_mixed[e]), 3),
            "plate_volume_ml": to_list(self.dish_volume, 1.0 / ML),
            "plate_coverage": to_list(self.coverage),
            "plate_pour_temperature_c": to_list(self.mean_pour_temperature, digits=2),
            "plate_relative_concentration": to_list(self.relative_concentration),
            "plate_open_exposure_s": to_list(self.dish_exposure_s, digits=2),
            "plate_open_exposure_outside_sterile_field_s": to_list(self.dish_exposure_outside_field_s, digits=2),
            "plate_checks": {name: [bool(v) for v in values[e]] for name, values in quality.items()},
            "simulated_time_s": round(float(self.time_s[e]), 2),
        }
