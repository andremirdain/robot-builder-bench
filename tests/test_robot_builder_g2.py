"""The curvature-continuous (G2) blend that rounds the cast parts of the arm family."""

import numpy as np

from robot_builder.cad.mesh import g2_corner, g2_profile


def _curvature(points: np.ndarray) -> np.ndarray:
    d1 = np.gradient(points, axis=0)
    d2 = np.gradient(d1, axis=0)
    return np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3


def test_robot_builder_g2_corner_starts_and_ends_with_no_curvature():
    curve = g2_corner((1.0, 0.0), (0.0, 0.0), (0.0, 1.0), points=400)
    assert np.allclose(curve[0], (1.0, 0.0)) and np.allclose(curve[-1], (0.0, 1.0))
    k = _curvature(curve)[3:-3]
    assert k[0] < 0.02 * k.max() and k[-1] < 0.02 * k.max()
    peak = int(np.argmax(k))
    assert abs(peak - len(k) / 2) < 3  # one peak, in the middle
    assert np.all(np.diff(k[:peak]) > -1e-6) and np.all(np.diff(k[peak:]) < 1e-6)
    # inside the corner's triangle, so a blend never grows a part
    assert np.all(curve >= -1e-12) and np.all(curve.sum(axis=1) <= 1.0 + 1e-12)
    # an arc of the same setback jumps to curvature 1 at once; the blend peaks higher, in the middle
    assert 1.2 < k.max() < 3.0


def test_robot_builder_g2_corner_takes_rings_of_points():
    angles = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    wall = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(12)])
    top = np.column_stack([0.6 * np.cos(angles), 0.6 * np.sin(angles), np.full(12, 0.4)])
    corner = np.column_stack([np.cos(angles), np.sin(angles), np.full(12, 0.4)])
    rings = g2_corner(wall, corner, top, points=8)
    assert rings.shape == (9, 12, 3)
    assert np.allclose(rings[:, 5], g2_corner(wall[5], corner[5], top[5], points=8))


def test_robot_builder_g2_profile_rounds_only_what_it_is_asked_to():
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    rounded = g2_profile(square, [0.0, 0.2, 0.0, 0.0], points=6)
    assert np.allclose(rounded[0], square[0]) and np.allclose(rounded[-1], square[-1])
    assert len(rounded) == 1 + 7 + 1 + 1
    assert np.allclose(rounded[1], (0.8, 0.0)) and np.allclose(rounded[7], (1.0, 0.2))
    assert any(np.allclose(p, (1.0, 1.0)) for p in rounded)  # the corner with setback 0 stays sharp
    # a setback longer than the legs is cut back, so neighbouring blends cannot cross
    greedy = g2_profile(square, 5.0, points=6)
    assert np.allclose(greedy[1], (0.52, 0.0)) and np.allclose(greedy[7], (1.0, 0.48))
