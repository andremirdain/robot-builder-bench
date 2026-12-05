"""Rigid transforms as ``(R, p)`` with ``R`` a 3x3 rotation matrix and ``p`` a 3-vector.

Kept tiny and dependency-light (numpy only): the compiler has to be deterministic, and everything
here is exact up to floating-point rounding.
"""

from __future__ import annotations

import math

import numpy as np

Transform = tuple[np.ndarray, np.ndarray]


def identity() -> Transform:
    return np.eye(3), np.zeros(3)


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_xyz_deg(angles) -> np.ndarray:
    """Rotation from intrinsic x-y-z Euler angles in degrees (rotate about x, then the new y, then the new z)."""
    ax, ay, az = (math.radians(float(a)) for a in angles)
    return rot_x(ax) @ rot_y(ay) @ rot_z(az)


def frame(pos=(0.0, 0.0, 0.0), z=(0.0, 0.0, 1.0), x=None) -> Transform:
    """A frame at ``pos`` whose +Z is ``z`` and whose +X is ``x`` projected perpendicular to it."""
    z_axis = np.asarray(z, dtype=float)
    z_axis = z_axis / np.linalg.norm(z_axis)
    if x is None:
        x = (1.0, 0.0, 0.0) if abs(z_axis[0]) < 0.9 else (0.0, 1.0, 0.0)
    x_axis = np.asarray(x, dtype=float)
    x_axis = x_axis - z_axis * float(x_axis @ z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    return np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis]), np.asarray(pos, dtype=float)


def compose(a: Transform, b: Transform) -> Transform:
    """``a`` then ``b`` expressed in ``a``: maps points in b's frame to a's parent frame."""
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def inverse(t: Transform) -> Transform:
    return t[0].T, -(t[0].T @ t[1])


def apply(t: Transform, point) -> np.ndarray:
    return t[0] @ np.asarray(point, dtype=float) + t[1]


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix, with w >= 0."""
    m = R
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def rotation_from_quat_wxyz(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def fmt(values, digits: int = 6) -> str:
    """Space-separated numbers for MJCF attributes, rounded so equal designs give equal bytes."""
    out = []
    for v in np.asarray(values, dtype=float).ravel():
        r = round(float(v), digits)
        out.append("0" if r == 0 else f"{r:.{digits}f}".rstrip("0").rstrip("."))
    return " ".join(out)
