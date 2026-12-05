"""Public-observation reference policy and deliberate errors for the aspiration workcell.

Waypoints command ordinary tool positions, grips, dish tilt and vacuum. They do
not edit body poses, transferred volume, collisions or the benchmark verdict.
"""
import math


VARIANTS = ('pass', 'scrape', 'spill', 'tip_contact')


def _above(point, dz):
    return (point[0], point[1], point[2] + dz)


def _sample(waypoints, t):
    """Piecewise smooth Cartesian command; repeated targets create deliberate pauses."""
    i = next((i for i, (end, _) in enumerate(waypoints) if end > t), len(waypoints))
    if i == 0:
        return waypoints[0][1]
    if i == len(waypoints):
        return waypoints[-1][1]
    t0, start = waypoints[i - 1]
    t1, end = waypoints[i]
    s = (t - t0) / (t1 - t0)
    s = s * s * (3 - 2 * s)
    return tuple(a + (b - a) * s for a, b in zip(start, end))


class Reference:
    """Reference('pass').act(obs) uses exactly the public harness action surface."""

    def __init__(self, variant='pass'):
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant {variant!r}. Choose from {VARIANTS}.')
        self.variant = variant
        self.reset()

    def reset(self, info=None):
        self.left_path = self.right_path = None
        self.phase = 'approach lid'
        self.pump_finished = False

    def _plan(self, obs):
        home = tuple(obs['dish_pos'])
        raised = _above(home, 0.055)
        lid = tuple(obs['lid_pos'])
        rest = tuple(obs['lid_rest'])
        rack = tuple(obs['pipette_rack'])
        carry_lid = _above(lid, 0.057)
        over_rest = _above(rest, 0.057)
        carry_tool = _above(rack, 0.108)
        # Pass vertically through the rim opening, on the low side of the dish.
        offset = obs['pipette_pos'][2] - obs['tip_pos'][2]
        tilt = math.radians(8.0)

        def collar_at(x, z):
            # x and z are measured along and above the tilted dish floor.
            return (raised[0] + x * math.cos(tilt) + z * math.sin(tilt),
                    raised[1], raised[2] - x * math.sin(tilt) + z * math.cos(tilt) + offset)

        collar = collar_at(0.0415, 0.0012)
        hover = _above(collar, 0.074)
        # At the lid-rest detour, the working tip meets the parked lid.
        touch_lid = _above(rest, offset)
        detour = self.variant == 'tip_contact'
        over_lid = _above(touch_lid, 0.11)
        self.left_path = [
            (0.0, obs['left_pos']), (4.44, obs['left_pos']), (5.43, home),
            (5.80, home), (6.49, raised), (17.05, raised),
            (17.75, home), (18.09, home), (19.1, obs['left_pos']),
        ]
        self.right_path = [
            (0.0, obs['right_pos']), (0.65, carry_lid), (1.21, lid),
            (1.47, lid), (1.99, carry_lid), (2.79, over_rest),
            (3.24, rest), (3.48, rest), (3.91, over_rest),
            (4.70, _above(rack, 0.052)), (5.19, rack), (5.49, rack),
            (6.20, carry_tool), (6.82, over_lid if detour else hover),
            (7.50, touch_lid if detour else hover), (7.61, touch_lid if detour else hover),
            (8.23, over_lid if detour else hover), (8.98, hover),
            (9.61, collar), (9.98, collar),
        ]
        if self.variant == 'scrape':
            # Enter the floor contact band, then travel across the floor while
            # the vacuum remains active. Both geometric events are observable.
            for t, x, z in [(10.22, .0415, .00035), (10.88, .018, .00035),
                            (11.09, .018, .0017), (11.43, .0415, .0012)]:
                self.right_path.append((t, collar_at(x, z)))
        self.right_path.extend([
            (15.60, collar), (16.32, hover), (17.18, carry_tool),
            (18.00, rack), (18.29, rack), (19.10, _above(rack, 0.081)),
        ])

    def act(self, obs):
        t = obs['t']
        if self.left_path is None or t == 0.0:
            self.reset()
            self._plan(obs)
        if t >= 20.0:
            self.phase = 'finished'
            return None
        angle_profile = [(0, (0,)), (6.55, (0,)), (7.07, (8,))]
        if self.variant == 'spill':
            angle_profile += [(7.72, (45,)), (7.97, (45,)), (8.76, (8,))]
        angle_profile += [(16.34, (8,)), (17.0, (0,))]
        tilted = _sample(angle_profile, t)[0]
        if t >= 9.62 and obs['liquid']['remaining_ml'] <= 1.0:
            self.pump_finished = True
        suction = 9.64 <= t < 15.56 and not self.pump_finished
        self.phase = next(title for end, title in (
            (1.47, 'grasp lid'), (3.48, 'park lid'), (5.49, 'pick up pipette'),
            (6.55, 'lift dish level'), (7.07, 'tilt dish to pool media'), (8.98, 'position pipette'),
            (9.64, 'lower tip into pool'), (15.60, 'aspirate media'),
            (16.34, 'withdraw tip'), (17.75, 'level and return dish'),
            (18.29, 'park pipette'), (20.0, 'release and retreat'),
        ) if t < end)
        return {
            'left': {'pos': _sample(self.left_path, t), 'grip': 5.56 <= t < 17.92,
                     'tilt_deg': tilted},
            'right': {'pos': _sample(self.right_path, t),
                      'grip': 1.32 <= t < 3.36 or 5.32 <= t < 18.16},
            'suction': suction,
        }


_reference = Reference()


def reset(info):
    _reference.reset(info)


def act(obs):
    return _reference.act(obs)
