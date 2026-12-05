"""Quasi-static hydrostatics and outflow of a tilted axisymmetric vessel.

The liquid surface is taken to be a horizontal plane (no sloshing). For a vessel tilted by
``theta`` from upright and holding volume ``V`` the plane's height above the lowest point of
the rim is the *head*. A positive head drives a free outflow through the part of the mouth
below the plane, computed with Torricelli's law integrated over that part of the opening
(the partially-full-orifice / circular-weir formula).

The head is tabulated once per vessel over ``(theta, V)`` from a weighted sampling of the
interior, then interpolated in torch for all environments at once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from wetlab_arena.spec import GRAVITY_M_S2


class TiltedVessel:
    """Axisymmetric vessel with an open circular mouth at the top of its interior profile."""

    def __init__(
        self,
        inner_profile: Sequence[tuple[float, float]],
        num_tilt: int = 181,
        num_volume: int = 129,
        num_z: int = 240,
        num_x: int = 96,
        device: torch.device | str = "cpu",
    ):
        """
        Args:
            inner_profile: ``(z, radius)`` knots of the interior, from the inner floor to the rim,
                in the vessel frame (origin on the axis, +Z towards the mouth).
            num_tilt: Tilt samples over ``[0, pi]``.
            num_volume: Volume samples over ``[0, capacity]``.
            num_z: Axial integration slices.
            num_x: Lateral integration samples per slice.
            device: Device of the lookup tables.
        """
        profile = np.asarray(inner_profile, dtype=np.float64)
        assert profile.ndim == 2 and profile.shape[1] == 2 and len(profile) >= 2
        assert np.all(np.diff(profile[:, 0]) > 0.0), "Profile z must increase from the floor to the rim."
        self.floor_z = float(profile[0, 0])
        self.rim_z = float(profile[-1, 0])
        self.mouth_radius = float(profile[-1, 1])
        self.num_tilt = num_tilt
        self.num_volume = num_volume

        # Weighted interior samples. Tilting about +Y raises a point by z*cos(theta) + x*sin(theta),
        # so only the (z, x) distribution of volume matters; y is integrated out as a chord length.
        dz = (self.rim_z - self.floor_z) / num_z
        z = self.floor_z + (np.arange(num_z) + 0.5) * dz
        radius = np.interp(z, profile[:, 0], profile[:, 1])
        u = (np.arange(num_x) + 0.5) / num_x * 2.0 - 1.0
        x = radius[:, None] * u[None, :]
        chord = 2.0 * np.sqrt(np.maximum(radius[:, None] ** 2 - x**2, 0.0))
        weight = chord * (2.0 * radius[:, None] / num_x) * dz
        z_flat, x_flat, w_flat = np.repeat(z, num_x), x.ravel(), weight.ravel()
        self.capacity = float(w_flat.sum())

        thetas = np.linspace(0.0, math.pi, num_tilt)
        volumes = np.linspace(0.0, self.capacity, num_volume)
        head = np.zeros((num_tilt, num_volume), dtype=np.float64)
        hold = np.zeros(num_tilt, dtype=np.float64)
        for i, theta in enumerate(thetas):
            height = z_flat * math.cos(theta) + x_flat * math.sin(theta)
            order = np.argsort(height)
            height_sorted = height[order]
            cumulative = np.cumsum(w_flat[order])
            # Surface height as a function of contained volume.
            level = np.interp(volumes, cumulative, height_sorted, left=height_sorted[0])
            lip = self.rim_z * math.cos(theta) - self.mouth_radius * math.sin(theta)
            head[i] = level - lip
            hold[i] = np.interp(lip, height_sorted, cumulative, left=0.0, right=self.capacity)
        self._head = torch.tensor(head, dtype=torch.float32, device=device)
        self._hold = torch.tensor(hold, dtype=torch.float32, device=device)

    def to(self, device: torch.device | str) -> TiltedVessel:
        self._head = self._head.to(device)
        self._hold = self._hold.to(device)
        return self

    # -- lookups ---------------------------------------------------------------------------

    def _tilt_index(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        position = (theta.clamp(0.0, math.pi) / math.pi) * (self.num_tilt - 1)
        low = position.floor().long().clamp(0, self.num_tilt - 2)
        return low, low + 1, position - low

    def hold_volume(self, theta: torch.Tensor) -> torch.Tensor:
        """Largest volume [m^3] the vessel retains at tilt ``theta`` [rad]."""
        low, high, frac = self._tilt_index(theta)
        return self._hold[low] * (1.0 - frac) + self._hold[high] * frac

    def head(self, theta: torch.Tensor, volume: torch.Tensor) -> torch.Tensor:
        """Height [m] of the liquid surface above the lowest rim point; negative when nothing pours."""
        t_low, t_high, t_frac = self._tilt_index(theta)
        position = (volume.clamp(0.0, self.capacity) / self.capacity) * (self.num_volume - 1)
        v_low = position.floor().long().clamp(0, self.num_volume - 2)
        v_frac = position - v_low
        h00, h01 = self._head[t_low, v_low], self._head[t_low, v_low + 1]
        h10, h11 = self._head[t_high, v_low], self._head[t_high, v_low + 1]
        return (h00 * (1.0 - v_frac) + h01 * v_frac) * (1.0 - t_frac) + (h10 * (1.0 - v_frac) + h11 * v_frac) * t_frac

    def outflow(
        self, theta: torch.Tensor, volume: torch.Tensor, discharge_coefficient: torch.Tensor | float, num_nodes: int = 24
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Volumetric outflow [m^3/s] and mean exit speed [m/s] at tilt ``theta`` holding ``volume``.

        The mouth is a disc of radius R tilted by ``theta`` from horizontal. A point at in-plane
        distance ``s`` from the lowest rim point sits ``s*sin(theta)`` above it, so with head ``h``
        the liquid covers ``0 <= s <= min(2R, h/sin(theta))``. Each strip of width
        ``2*sqrt(s*(2R-s))`` discharges at ``sqrt(2*g*depth)``.
        """
        head = self.head(theta, volume).clamp(min=0.0)
        sin_theta = torch.sin(theta).clamp(min=1.0e-3)
        diameter = 2.0 * self.mouth_radius
        s_max = torch.minimum(head / sin_theta, torch.full_like(head, diameter))
        nodes = (torch.arange(num_nodes, device=head.device, dtype=head.dtype) + 0.5) / num_nodes
        s = s_max.unsqueeze(-1) * nodes
        depth = (head.unsqueeze(-1) - s * sin_theta.unsqueeze(-1)).clamp(min=0.0)
        width = 2.0 * torch.sqrt((s * (diameter - s)).clamp(min=0.0))
        speed = torch.sqrt(2.0 * GRAVITY_M_S2 * depth)
        strip = s_max.unsqueeze(-1) / num_nodes
        ideal_flow = (speed * width * strip).sum(dim=-1)
        wetted_area = (width * strip).sum(dim=-1)
        mean_speed = ideal_flow / wetted_area.clamp(min=1.0e-12)
        return discharge_coefficient * ideal_flow, mean_speed


# ---------------------------------------------------------------------------
# Pose helpers (quaternions are (x, y, z, w), as in Isaac Lab 3 and Arena)
# ---------------------------------------------------------------------------


def quat_rotate(quat_xyzw: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate ``vector`` (..., 3) by the unit quaternion ``quat_xyzw`` (..., 4)."""
    q_vec, q_w = quat_xyzw[..., :3], quat_xyzw[..., 3:4]
    t = 2.0 * torch.cross(q_vec, vector, dim=-1)
    return vector + q_w * t + torch.cross(q_vec, t, dim=-1)


def quat_rotate_inverse(quat_xyzw: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate ``vector`` by the inverse of ``quat_xyzw``."""
    conjugate = torch.cat([-quat_xyzw[..., :3], quat_xyzw[..., 3:4]], dim=-1)
    return quat_rotate(conjugate, vector)


def body_axis(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """World direction of a body's +Z axis."""
    z_axis = torch.zeros_like(quat_xyzw[..., :3])
    z_axis[..., 2] = 1.0
    return quat_rotate(quat_xyzw, z_axis)


def tilt_angle(axis_w: torch.Tensor) -> torch.Tensor:
    """Angle [rad] between a body's +Z axis and world up."""
    return torch.acos(axis_w[..., 2].clamp(-1.0, 1.0))


def pour_lip(
    position_w: torch.Tensor, axis_w: torch.Tensor, rim_z: float, mouth_radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lowest point of the rim and the direction a low-head stream leaves it.

    Returns:
        ``(lip_w, exit_direction_w)``. The exit direction is horizontal and outward while the
        mouth points above the horizon, and follows the vessel axis once it points below it.
    """
    up = torch.zeros_like(axis_w)
    up[..., 2] = 1.0
    # Steepest-descent direction within the mouth plane.
    down_in_plane = -(up - axis_w[..., 2:3] * axis_w)
    norm = down_in_plane.norm(dim=-1, keepdim=True)
    down_in_plane = torch.where(norm > 1.0e-6, down_in_plane / norm.clamp(min=1.0e-6), torch.zeros_like(down_in_plane))
    lip = position_w + axis_w * rim_z + down_in_plane * mouth_radius

    horizontal = axis_w.clone()
    horizontal[..., 2] = 0.0
    exit_direction = horizontal.clone()
    exit_direction[..., 2] = axis_w[..., 2].clamp(max=0.0)
    norm = exit_direction.norm(dim=-1, keepdim=True)
    exit_direction = torch.where(norm > 1.0e-6, exit_direction / norm.clamp(min=1.0e-6), torch.zeros_like(exit_direction))
    return lip, exit_direction


def ballistic_disc_hits(
    origin_w: torch.Tensor,
    velocity_w: torch.Tensor,
    disc_center_w: torch.Tensor,
    disc_normal_w: torch.Tensor,
    disc_radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where a free-falling stream crosses a set of discs.

    Args:
        origin_w: Stream start, shape (E, 3).
        velocity_w: Stream start velocity, shape (E, 3).
        disc_center_w: Disc centres, shape (E, K, 3).
        disc_normal_w: Disc unit normals, shape (E, K, 3).
        disc_radius: Disc radii, shape (K,) or (E, K).

    Returns:
        ``(time, distance)``, each (E, K): the first positive time at which the parabola crosses
        each disc's plane (``inf`` if it never does) and the crossing point's distance from the
        disc centre. A crossing counts as a hit when ``distance <= radius``; the caller decides.
    """
    gravity = torch.zeros_like(origin_w)
    gravity[..., 2] = -GRAVITY_M_S2
    a = 0.5 * (disc_normal_w * gravity.unsqueeze(1)).sum(dim=-1)
    b = (disc_normal_w * velocity_w.unsqueeze(1)).sum(dim=-1)
    c = (disc_normal_w * (origin_w.unsqueeze(1) - disc_center_w)).sum(dim=-1)

    inf = torch.full_like(a, float("inf"))
    eps = 1.0e-5
    # Quadratic branch.
    discriminant = b * b - 4.0 * a * c
    sqrt_disc = torch.sqrt(discriminant.clamp(min=0.0))
    safe_a = torch.where(a.abs() > 1.0e-9, a, torch.ones_like(a))
    root_1 = (-b - sqrt_disc) / (2.0 * safe_a)
    root_2 = (-b + sqrt_disc) / (2.0 * safe_a)
    root_1 = torch.where(root_1 > eps, root_1, inf)
    root_2 = torch.where(root_2 > eps, root_2, inf)
    quadratic = torch.where(discriminant >= 0.0, torch.minimum(root_1, root_2), inf)
    # Linear branch, for a disc whose plane contains the gravity direction.
    safe_b = torch.where(b.abs() > 1.0e-9, b, torch.ones_like(b))
    linear_root = -c / safe_b
    linear = torch.where((b.abs() > 1.0e-9) & (linear_root > eps), linear_root, inf)
    time = torch.where(a.abs() > 1.0e-9, quadratic, linear)

    finite_time = torch.where(torch.isfinite(time), time, torch.zeros_like(time)).unsqueeze(-1)
    point = origin_w.unsqueeze(1) + velocity_w.unsqueeze(1) * finite_time + 0.5 * gravity.unsqueeze(1) * finite_time**2
    distance = (point - disc_center_w).norm(dim=-1)
    distance = torch.where(torch.isfinite(time), distance, inf)
    _ = disc_radius  # Kept in the signature so callers pass geometry in one place.
    return time, distance


def fall_time_to_height(origin_w: torch.Tensor, velocity_w: torch.Tensor, height: torch.Tensor | float) -> torch.Tensor:
    """Time for a free-falling stream to reach world height ``height``; ``inf`` if it starts below it."""
    drop = origin_w[..., 2] - height
    v_z = velocity_w[..., 2]
    time = (v_z + torch.sqrt((v_z * v_z + 2.0 * GRAVITY_M_S2 * drop).clamp(min=0.0))) / GRAVITY_M_S2
    return torch.where(drop >= 0.0, time, torch.full_like(time, float("inf")))
