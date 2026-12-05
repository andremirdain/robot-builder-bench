"""Distal glass contacts from measured PhysX poses and contact points."""
import math

from wetlab_arena.spec import PetriDishSpec


SPEC = PetriDishSpec()
TIP_RADIUS_M = .00075  # radius of the distal cylinder in the pipette USD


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


def dish_contact_surface(point_in_floor):
    x, y, z = point_in_floor
    radius = math.hypot(x, y)
    if abs(z) <= .0004 and radius <= SPEC.base_outer_radius_m + .0003:
        return 'floor'
    if (SPEC.inner_radius_m - .0004 <= radius <= SPEC.base_outer_radius_m + .0004 and
            0 <= z <= SPEC.wall_inner_height_m + .0004):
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
            impulses, points, _, separations, counts, starts = self.view.get_contact_data(1.)
            counts = counts.numpy()
            if not counts.any():
                return
            starts = starts.numpy()
            impulses, points, separations = impulses.numpy().ravel(), points.numpy(), separations.numpy().ravel()
            for row in range(len(counts)):
                for column, other in enumerate(self.filters):
                    start = int(starts[row, column])
                    for i in range(start, start + int(counts[row, column])):
                        # Contact offsets can produce speculative points in free air.
                        if separations[i] <= 0 or (abs(impulses[i]) > 0 and separations[i] <= .0001):
                            yield other, points[i]
        except (AssertionError, AttributeError, RuntimeError, ValueError) as error:
            print(f'[contacts] Native pipette contact view interrupted: {error}', flush=True)
            self.view = None
