"""Distal glass contacts from measured PhysX poses and contact points."""
import math

from wetlab_arena.assets.aspiration_station import DISH_GRIP, SPEC
from wetlab_arena.assets.generate_usd import SEGMENTS_COLLISION


TIP_RADIUS_M = .00075  # radius of the distal cylinder in the pipette USD
_FACET_ANGLE = math.tau / SEGMENTS_COLLISION
_INNER_FACE = SPEC.inner_radius_m * math.cos(_FACET_ANGLE / 2)
_OUTER_FACE = SPEC.base_outer_radius_m * math.cos(_FACET_ANGLE / 2)


def mouth_intersects_lid_top(tip_in_lid, shaft_axis_in_lid):
    """Does the opening rim intersect the moving lid's solid top disk?"""
    x, y, z = tip_in_lid
    # If the opening straddles the outer rim, leave the decision to PhysX.
    if math.hypot(x, y) + TIP_RADIUS_M > SPEC.lid_outer_radius_m:
        return False
    vertical_extent = TIP_RADIUS_M * math.hypot(*shaft_axis_in_lid[:2])
    return (z - vertical_extent <= SPEC.lid_height_m and
            z + vertical_extent >= SPEC.lid_height_m - SPEC.lid_top_m)


def at_distal_tip(contact_in_tip):
    """Limit contacts to the distal millimetre of the physical glass tip."""
    x, y, z = contact_in_tip
    # Contact points lie on either surface, including small solver penetration.
    return -.0003 <= z <= .001 and math.hypot(x, y) <= TIP_RADIUS_M + .0003


def dish_contact_surface(point_in_floor, mouth_in_floor, normal_in_floor, collider=None):
    """Identify the face of a confirmed dish contact in the measured dish frame."""
    x, y, z = point_in_floor
    # The flat side of each 15-degree sector is a chord. Near its centre the
    # physical face lies 0.365 mm inside the nominal circular wall.
    angle = (math.floor(math.atan2(y, x) / _FACET_ANGLE) + .5) * _FACET_ANGLE
    nx, ny = math.cos(angle), math.sin(angle)
    point_side = x*nx + y*ny
    mx, my, mz = mouth_in_floor
    mouth_side = mx*nx + my*ny
    if z < -SPEC.base_floor_m / 2 or mz < -SPEC.base_floor_m / 2:
        return 'dish underside'
    if max(point_side, mouth_side) >= (_INNER_FACE + _OUTER_FACE) / 2:
        return 'dish exterior'
    # On CUDA a body-level filter also includes the exterior pinch tab.
    if (collider is None and x <= -.042 and abs(y) <= .008 and
            abs(z + SPEC.base_floor_m - DISH_GRIP[2]) <= .0025):
        return 'dish exterior'
    horizontal_face = abs(normal_in_floor[2]) > math.sqrt(.5)
    if collider != 'wall' and abs(z) <= .0004 and (collider == 'floor' or horizontal_face):
        return 'floor'
    if (z >= SPEC.wall_inner_height_m - .0004 and
            (horizontal_face or mz >= SPEC.wall_inner_height_m)):
        return 'dish exterior'
    # The point on the glass may lie slightly inside the dish surface due to
    # penetration. Only permit the interior face, backed by a real contact.
    if (collider != 'floor' and _INNER_FACE - (TIP_RADIUS_M + .0003) <= point_side and
            -.0004 <= z <= SPEC.wall_inner_height_m):
        return 'wall'
    return 'dish exterior'


class PipetteContactView:
    def __init__(self, physics, pipette_path, filter_paths):
        self.filters = tuple(filter_paths)
        self.view = None
        try:
            view = physics.create_rigid_contact_view(
                [pipette_path], filter_patterns=[list(self.filters)], max_contact_data_count=128)
            if view is None or not view.check() or view.filter_count != len(self.filters):
                raise RuntimeError('Could not bind the pipette and its contact filters')
            self.view = view
        except (AssertionError, AttributeError, RuntimeError, ValueError) as error:
            print(f'[contacts] Native pipette contact view unavailable: {error}', flush=True)

    def points(self):
        if self.view is None:
            return
        try:
            impulses, points, normals, separations, counts, starts = self.view.get_contact_data(1.)
            counts = counts.numpy()
            if not counts.any():
                return
            starts = starts.numpy()
            impulses, points, separations = impulses.numpy().ravel(), points.numpy(), separations.numpy().ravel()
            normals = normals.numpy()
            for row in range(len(counts)):
                for column, other in enumerate(self.filters):
                    start = int(starts[row, column])
                    for i in range(start, start + int(counts[row, column])):
                        # Contact offsets can produce speculative points in free air.
                        if separations[i] <= 0 or (abs(impulses[i]) > 0 and separations[i] <= .0001):
                            yield other, points[i], normals[i], float(separations[i])
        except (AssertionError, AttributeError, RuntimeError, ValueError) as error:
            print(f'[contacts] Native pipette contact view interrupted: {error}', flush=True)
            self.view = None
