"""Seeded, kinematic two-arm workcell for the glass-pipette aspiration task.

Coordinates are metres, +z up. The dish origin is its internal floor centre.
Positive tilt about +y lowers the +x edge. Grasp closure near a grasp site
establishes a rigid attachment; glass, jaw compliance and hose loads are not
simulated. This module has no dependency on a controller or scoring policy.
"""
from __future__ import annotations

import math
import random

DISH_RADIUS = 0.044
WALL_HEIGHT = 0.014
TIP_OFFSET = 0.095
TIP_RADIUS = 0.0008
GRASP_TOLERANCE = 0.005
MAX_SPEED = 0.45
MAX_TILT_SPEED = 65.0
ARM_BASES = {"left": (-0.260, 0.100, 0.076), "right": (0.270, 0.115, 0.076)}


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def scale(a, n):
    return tuple(x * n for x in a)


def rotate_y(a, angle_deg):
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return (c * a[0] + s * a[2], a[1], -s * a[0] + c * a[2])


def _towards(start, end, limit):
    delta = sub(end, start)
    length = math.hypot(*delta)
    return add(start, scale(delta, min(1.0, limit / length))) if length else start


def _inside_cylinder(point, centre, radius, below, above):
    return (math.hypot(point[0] - centre[0], point[1] - centre[1]) <= radius
            and below <= point[2] - centre[2] <= above)


class AspirationScene:
    """Positions in commands target the gripping centre of the selected hand."""

    def __init__(self, seed=0):
        rng = random.Random(seed)
        self.dish_home = (rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), 0.018)
        self.lid_rest = (0.121, 0.076, 0.028)
        self.pipette_rack = (0.140, -0.021, 0.132)
        self.dish_pos = self.dish_home
        self.lid_pos = add(self.dish_home, (0.0, 0.0, WALL_HEIGHT + 0.0015))
        self.pipette_pos = self.pipette_rack
        self.dish_tilt_deg = 0.0
        self.left_pos = (-0.115, -0.062, 0.124)
        self.right_pos = (0.112, -0.084, 0.179)
        self.left_held = self.right_held = None
        self.left_grip = self.right_grip = False
        self.suction = False
        self.time = 0.0
        self.dropped = set()
        self._fall_speed = {}
        self._lid_removed = False
        self._grasp_offsets = {}
        self._interval_contacts = set()

    @property
    def tip_pos(self):
        return add(self.pipette_pos, (0.0, 0.0, -TIP_OFFSET))

    @property
    def lid_parked(self):
        return self.right_held != "lid" and math.dist(self.lid_pos, self.lid_rest) <= 0.005

    @property
    def dish_supported(self):
        return (self.left_held != "dish" and math.dist(self.dish_pos, self.dish_home) <= 0.005
                and abs(self.dish_tilt_deg) <= 2.0)

    def _release(self, obj):
        if obj == "dish" and self.dish_supported:
            self.dish_pos, self.dish_tilt_deg = self.dish_home, 0.0
        elif obj == "lid" and self.lid_parked:
            self.lid_pos = self.lid_rest
        elif obj == "pipette" and math.dist(self.pipette_pos, self.pipette_rack) <= 0.005:
            self.pipette_pos = self.pipette_rack
        else:
            self.dropped.add(obj)
            self._fall_speed[obj] = 0.0

    def _arm(self, arm, command, dt):
        current = getattr(self, arm + "_pos")
        pos = command.get("pos", current)
        if len(pos) != 3 or not all(math.isfinite(x) for x in pos):
            raise ValueError(f"{arm}.pos must contain three finite coordinates")
        # Bound both command speed and workspace. Each hand can reach the
        # centre, the lid rest and the rack without crossing its rear joint.
        pos = tuple(max(lo, min(hi, v)) for v, lo, hi in zip(pos, (-0.30, -0.19, 0.001), (0.30, 0.19, 0.33)))
        if arm == "left":
            target = float(command.get("tilt_deg", self.dish_tilt_deg))
            if not math.isfinite(target):
                raise ValueError("left.tilt_deg must be finite")
            target = max(-70.0, min(70.0, target))
        # The procedural linkage has two fixed lengths; clip commands outside
        # its reachable sphere rather than stretching a link in the video.
        wrist_offset = (rotate_y((-0.071, 0, 0.009), self.dish_tilt_deg)
                        if arm == "left" else (0, 0, 0.048))
        wrist = _towards(ARM_BASES[arm], add(pos, wrist_offset), 0.420)
        pos = _towards(current, sub(wrist, wrist_offset), dt * MAX_SPEED)
        held = getattr(self, arm + "_held")
        was_closed = getattr(self, arm + "_grip")
        closed = command.get("grip", was_closed)
        if not isinstance(closed, bool):
            raise ValueError(f"{arm}.grip must be a boolean")
        setattr(self, arm + "_pos", pos)
        setattr(self, arm + "_grip", closed)
        if held:
            setattr(self, held + "_pos", add(pos, self._grasp_offsets[held]))
            if held == "dish":
                self.dish_tilt_deg += max(-dt * MAX_TILT_SPEED, min(dt * MAX_TILT_SPEED, target - self.dish_tilt_deg))
            if not closed:
                setattr(self, arm + "_held", None)
                self._release(held)
        elif closed and not was_closed:
            choices = ["lid", "pipette"] if arm == "right" else ["dish"]
            nearest = min(choices, key=lambda obj: math.dist(pos, getattr(self, obj + "_pos")))
            obj_pos = getattr(self, nearest + "_pos")
            if math.dist(pos, obj_pos) <= GRASP_TOLERANCE:
                setattr(self, arm + "_held", nearest)
                self._grasp_offsets[nearest] = sub(obj_pos, pos)
                self._fall_speed.pop(nearest, None)

    def _drop(self, dt):
        for obj in list(self._fall_speed):
            p = getattr(self, obj + "_pos")
            floor = {"dish": 0.003, "lid": 0.012, "pipette": TIP_OFFSET}[obj]
            speed = self._fall_speed[obj] + 9.81 * dt
            z = max(floor, p[2] - dt * speed)
            setattr(self, obj + "_pos", (p[0], p[1], z))
            if z == floor:
                del self._fall_speed[obj]
            else:
                self._fall_speed[obj] = speed

    def _contacts_at(self, point, local):
        if self.right_held != "pipette":
            return []
        r = math.hypot(*local[:2])
        touched = []
        if r <= DISH_RADIUS + TIP_RADIUS and local[2] <= TIP_RADIUS:
            touched.append("floor")
            if local[2] < -TIP_RADIUS:
                touched.append("floor penetration")
        if DISH_RADIUS - TIP_RADIUS <= r <= DISH_RADIUS + 0.0025 and -0.002 <= local[2] <= WALL_HEIGHT:
            touched.append("wall")
        if _inside_cylinder(point, self.lid_pos, 0.047, -0.009, 0.001):
            touched.append("lid")
        if point[2] <= TIP_RADIUS:
            touched.append("bench")
        if _inside_cylinder(point, self.lid_rest, 0.049, -0.03, -0.013):
            touched.append("lid_rest")
        # Rack is U-shaped and open toward the work area. Its rear support is
        # the protrusion behind the pipette, not the empty rack opening.
        q = sub(point, self.pipette_rack)
        if abs(q[0]) <= 0.017 and 0.014 <= q[1] <= 0.025 and -0.13 <= q[2] <= -0.014:
            touched.append("rack")
        if math.dist(point, self._wrist("left")) <= 0.015:
            touched.append("robot")
        return touched

    def tip_contacts(self):
        point = self.tip_pos
        local = rotate_y(sub(point, self.dish_pos), -self.dish_tilt_deg)
        return sorted(self._interval_contacts.union(self._contacts_at(point, local)))

    def step(self, action, dt=0.02):
        if not 0 < dt <= 0.1:
            raise ValueError("The scene requires 0 < dt <= 0.1 s")
        if set(action) - {"left", "right", "suction"}:
            raise ValueError("Unknown action key")
        before = self.tip_pos
        before_local = rotate_y(sub(before, self.dish_pos), -self.dish_tilt_deg)
        held_tool = self.right_held == "pipette"
        self._interval_contacts.clear()
        for arm in ("left", "right"):
            cmd = action.get(arm, {})
            allowed = {"pos", "grip", "tilt_deg"} if arm == "left" else {"pos", "grip"}
            if set(cmd) - allowed:
                raise ValueError(f"Unknown {arm} action key")
            self._arm(arm, cmd, dt)
        self._drop(dt)
        if self.right_held == "lid" and math.dist(self.lid_pos, add(self.dish_pos, (0, 0, WALL_HEIGHT + 0.0015))) > 0.008:
            self._lid_removed = True
        if not self._lid_removed and self.right_held != "lid":
            self.lid_pos = add(self.dish_pos, rotate_y((0, 0, WALL_HEIGHT + 0.0015), self.dish_tilt_deg))
        self.suction = action.get("suction", self.suction)
        if not isinstance(self.suction, bool):
            raise ValueError("suction must be a boolean")
        if held_tool and self.right_held == "pipette":
            # Sample in both the bench and moving dish frames; a policy can
            # otherwise jump through a thin floor or lid between control ticks.
            after = self.tip_pos
            after_local = rotate_y(sub(after, self.dish_pos), -self.dish_tilt_deg)
            n = math.ceil(max(math.dist(before, after), math.dist(before_local, after_local)) / 0.0005)
            for i in range(1, n):
                f = i / n
                world = add(before, scale(sub(after, before), f))
                local = add(before_local, scale(sub(after_local, before_local), f))
                self._interval_contacts.update(self._contacts_at(world, local))
        self.time += dt
        return self.observe()

    def observe(self):
        return {
            "t": self.time,
            **{key: list(getattr(self, key)) for key in (
                "left_pos", "right_pos", "dish_pos", "lid_pos", "pipette_pos",
                "tip_pos", "dish_home", "lid_rest", "pipette_rack")},
            **{key: getattr(self, key) for key in (
                "left_grip", "right_grip", "left_held", "right_held", "dish_tilt_deg",
                "lid_parked", "dish_supported", "suction")},
            "tip_local": list(rotate_y(sub(self.tip_pos, self.dish_pos), -self.dish_tilt_deg)),
            "tip_contacts": self.tip_contacts(), "dropped": sorted(self.dropped),
        }

    def _wrist(self, arm):
        if arm == "left":
            tilt = self.dish_tilt_deg if self.left_held else 0.0
            return add(self.left_pos, rotate_y((-0.071, 0.0, 0.009), tilt))
        return add(self.right_pos, (0.0, 0.0, 0.048))

    def arm_points(self, arm):
        """Two-link elbow-up inverse kinematics used by the scene cameras."""
        shoulder, wrist = ARM_BASES[arm], self._wrist(arm)
        delta = sub(wrist, shoulder)
        length = math.hypot(*delta)
        axis = scale(delta, 1.0 / length)
        # An elbow-up hint chooses a consistent redundant elbow orientation.
        hint = (-0.22 if arm == "left" else 0.22, 0.30, 1.0)
        normal = sub(hint, scale(axis, sum(x*y for x, y in zip(axis, hint))))
        normal = scale(normal, 1.0 / math.hypot(*normal))
        upper, lower = 0.212, 0.211
        length = min(upper + lower, length)
        along = (upper**2 - lower**2 + length**2) / (2 * length)
        height = math.sqrt(max(0.0, upper**2 - along**2))
        elbow = add(shoulder, add(scale(axis, along), scale(normal, height)))
        return shoulder, elbow, wrist

    def primitives(self, media_ml=None, waste_ml=0., surface_z=None, spilled_ml=0., spill_pos=None):
        """Metric geometry for the workcell camera.

        Endpoints, centres, half extents and face points are in world metres.
        A box tilt is degrees about world +y. The horizontal free-surface
        height provided by the fluid model is an absolute world z coordinate.
        """
        out = []

        def box(name, center, half, color, tilt=0.):
            out.append(dict(name=name, type="box", center=center, half=half, tilt=tilt, color=color))

        def sphere(name, center, r, color):
            out.append(dict(name=name, type="sphere", center=center, r=r, color=color))

        def rod(name, a, b, r, color, kind="cylinder"):
            out.append(dict(name=name, type=kind, a=a, b=b, r=r, color=color))

        def face(name, points, color):
            out.append(dict(name=name, type="face", points=points, color=color))

        def band(name, center, radius, z0, z1, color, angle=0.):
            rod(name, add(center, rotate_y((0, 0, z0), angle)),
                add(center, rotate_y((0, 0, z1), angle)), radius, color)

        def circle(name, center, radius, height, tilt, thickness, color, count=44):
            points = [add(center, rotate_y((radius * math.cos(i*math.tau/count),
                                           radius * math.sin(i*math.tau/count), height), tilt))
                      for i in range(count)]
            for i, a in enumerate(points):
                rod(f"{name}_{i}", a, points[(i + 1) % count], thickness, color, "capsule")

        steel = (0.48, 0.57, 0.61, 1)
        chrome = (0.76, 0.82, 0.82, 1)
        white = (0.82, 0.86, 0.86, 1)
        graphite = (0.14, 0.18, 0.20, 1)
        black = (0.055, 0.081, 0.093, 1)
        teal = (0.13, 0.61, 0.62, 1)
        amber = (0.97, 0.58, 0.20, 1)
        glass = (0.68, 0.86, 0.88, 0.37)
        glass_edge = (0.54, 0.74, 0.76, 1)
        media = (0.90, 0.30, 0.48, 0.88)

        # Stainless work deck, raised front grille, two low rear shelf rails.
        box("hood_worktop", (0, 0.005, -0.012), (0.374, 0.225, 0.012), steel)
        box("hood_front_fascia", (0, -0.215, -0.023), (0.374, 0.006, 0.014), graphite)
        box("hood_back", (0, 0.225, 0.153), (0.374, 0.010, 0.175), white)
        box("hood_rear_grille", (0, 0.211, 0.038), (0.356, 0.002, 0.024), graphite)
        for i in range(6):
            box(f"vent_blade_{i}", (0, 0.207, 0.016 + 0.008*i), (0.356, 0.002, 0.0014), steel)
        box("hood_lamp", (0, 0.207, 0.310), (0.35, 0.008, 0.004), (0.91, 0.99, 0.97, 1))
        for i in range(17):
            box(f"front_slot_{i}", (-0.32 + 0.04*i, -0.177, 0.0003), (0.012, 0.0022, 0.0002), graphite)

        for i, a in enumerate((35, 155, 270)):
            v = math.radians(a)
            x = self.dish_home[0] + 0.035*math.cos(v)
            y = self.dish_home[1] + 0.035*math.sin(v)
            rod(f"dish_standoff_{i}", (x, y, 0.0005), (x, y, self.dish_home[2]-0.002),
                0.005, graphite)
        band("lid_fixture", self.lid_rest, 0.050, -0.027, -0.021, graphite)
        for i in range(3):
            angle = math.tau*i/3
            q = add(self.lid_rest, (0.043*math.cos(angle), 0.043*math.sin(angle), 0))
            band(f"lid_fixture_pad_{i}", q, 0.0045, -0.021, -0.008, teal)
        rx, ry, rz = self.pipette_rack
        box("rack_base", (rx, ry+0.014, 0.004), (0.022, 0.022, 0.004), graphite)
        box("rack_back", (rx, ry+0.020, (rz-0.016)/2), (0.015, 0.004, (rz-0.016)/2), steel)
        for sign in (-1, 1):
            box(f"rack_fork_{sign}", (rx+sign*0.010, ry+0.009, rz-0.017), (0.003, 0.014, 0.003), steel)

        bottle = (-0.152, 0.158, 0)
        band("waste_bottle", bottle, 0.022, 0.002, 0.084, (0.58, 0.74, 0.72, 0.4))
        band("waste_base", bottle, 0.0225, 0, 0.004, graphite)
        band("waste_cap", bottle, 0.021, 0.084, 0.095, teal)
        band("waste_connector", bottle, 0.006, 0.094, 0.102, graphite)
        if waste_ml > 0.001:
            band("waste_collected", bottle, 0.0205, 0.004,
                 0.004 + min(0.078, waste_ml * 1e-6 / (math.pi * 0.0205**2)), media)

        if spilled_ml > 0.001:
            # A thin puddle on the deck. The scorer supplies the first spill
            # location so returning the dish never drags the puddle with it.
            cx, cy = (spill_pos or (self.dish_home[0] + DISH_RADIUS, self.dish_home[1]))[:2]
            # Radius scales as sqrt(volume) at a fixed illustrative depth.
            radius = math.sqrt(spilled_ml * 1e-6 / (math.pi * 0.0016))
            puddle = []
            for i in range(42):
                a = math.tau * i / 42
                irregularity = 1 + 0.09 * math.cos(3*a) + 0.04 * math.sin(5*a)
                puddle.append((cx + radius*math.cos(a)*irregularity,
                               cy + radius*math.sin(a)*irregularity*0.87, 0.00045))
            face("media_spill", puddle, media)
        for arm in ("left", "right"):
            p, e, w = self.arm_points(arm)
            accent = teal if arm == "left" else amber
            band(f"{arm}_mount", p, 0.038, -0.075, -0.067, graphite)
            band(f"{arm}_base", p, 0.031, -0.067, -0.021, white)
            band(f"{arm}_base_ring", p, 0.032, -0.03, -0.025, accent)
            for i, (a, b, r) in enumerate(((p, e, 0.026), (e, w, 0.0195))):
                direction = sub(b, a)
                rod(f"{arm}_link_{i}", add(a,scale(direction,0.07)), add(a,scale(direction,0.88)),
                    r, white, "capsule")
                rod(f"{arm}_servo_{i}", add(a,scale(direction,0.88)), add(a,scale(direction,0.975)),
                    r*0.83, graphite)
                rod(f"{arm}_sleeve_{i}", add(a,scale(direction,0.73)), add(a,scale(direction,0.76)),
                    r*1.02, chrome)
            for i, joint in enumerate((p, e, w)):
                radius = (0.033, 0.0285, 0.020)[i]
                sphere(f"{arm}_joint_{i}", joint, radius, graphite)
                a, b = add(joint,(0,-radius*0.88,0)), add(joint,(0,-radius*1.05,0))
                rod(f"{arm}_joint_face_{i}", a, b, radius*0.65, steel)
                rod(f"{arm}_joint_cap_{i}", b, add(b,(0,-0.0016,0)), radius*0.43, accent)
            if arm == "left":
                center = self.left_pos
                tilt = self.dish_tilt_deg if self.left_held else 0.
                xf = lambda local: add(center, rotate_y(local, tilt))
                half_gap = 0.043 if self.left_grip else 0.055
                box("left_palm", xf((-0.065,0,0.009)), (0.015,0.026,0.008), graphite, tilt)
                for i in (-1,1):
                    start = xf((-0.066, i*0.017, 0.009))
                    bend = xf((-0.040, i*half_gap, 0.009))
                    end = xf((0, i*half_gap, 0.008))
                    rod(f"left_cantilever_{i}", start, bend, 0.0045, chrome, "capsule")
                    rod(f"left_jaw_{i}", bend, end, 0.004, graphite, "capsule")
                    box(f"left_pad_{i}", end, (0.008, 0.002, 0.004), teal, tilt)
            else:
                # Wide jaws span a lid. Closed jaws land against the tool collar.
                center = self.right_pos
                if self.right_held == "pipette":
                    half_gap = 0.0115
                elif self.right_held == "lid":
                    half_gap = 0.047
                else:
                    half_gap = 0.007 if self.right_grip else 0.054
                box("right_palm", add(center,(0,0,0.042)), (0.013,0.027,0.009), graphite)
                for i in (-1,1):
                    top = add(center,(0, i*half_gap, 0.035))
                    pad = add(center,(0, i*half_gap, 0))
                    rod(f"right_carriage_{i}", add(center,(0,i*0.012,0.042)), top, 0.005, chrome, "capsule")
                    rod(f"right_jaw_{i}", top, pad, 0.0035, graphite, "capsule")
                    box(f"right_pad_{i}", pad, (0.006,0.002,0.004), amber)

        d, tilt = self.dish_pos, self.dish_tilt_deg
        band("dish_floor", d, DISH_RADIUS + 0.001, -0.002, 0, glass, tilt)
        circle("dish_lower", d, DISH_RADIUS + 0.0006, 0, tilt, 0.00065, glass_edge, 32)
        circle("dish_rim", d, DISH_RADIUS + 0.0006, WALL_HEIGHT, tilt, 0.0009, glass_edge, 48)
        # Open wall with separate faces: the pipette really enters the cavity.
        walls = []
        for i in range(32):
            angle = i * math.tau / 32
            edge = (DISH_RADIUS*math.cos(angle), DISH_RADIUS*math.sin(angle))
            walls.append([add(d,rotate_y((*edge,z),tilt)) for z in (0,WALL_HEIGHT)])
        for i, (low, high) in enumerate(walls):
            nxt = walls[(i+1)%len(walls)]
            face(f"dish_wall_{i}", [low,nxt[0],nxt[1],high], (0.66,0.85,0.89,0.18))

        band("lid_top", self.lid_pos, 0.047, -0.0008, 0.0007, glass)
        circle("lid_rim", self.lid_pos, 0.047, -0.007, 0, 0.001, glass_edge, 32)
        circle("lid_top_rim", self.lid_pos, 0.047, 0, 0, 0.0007, glass_edge, 32)

        if media_ml is not None and media_ml > 1e-5:
            if surface_z is None:
                surface_z = self._surface_height(media_ml)
            polygon = self._surface_polygon(surface_z)
            if len(polygon) >= 3:
                face("pooled_media", polygon, media)
                # Thin highlights trace the visible meniscus on a tilted dish.
                for i, p in enumerate(polygon):
                    nxt = polygon[(i+1)%len(polygon)]
                    if math.dist(p, nxt) > 0.0001:
                        rod(f"meniscus_{i}", p, nxt, 0.00038, (0.94,0.52,0.63,1), "capsule")

        # Clear glass with a visible outline and tapered distal opening.
        collar, tip = self.pipette_pos, self.tip_pos
        rod("glass_barrel", add(tip,(0,0,0.016)), add(collar,(0,0,-0.011)),
            0.00265, (0.51, 0.77, 0.81, 0.88))
        rod("glass_distal_neck", add(tip,(0,0,0.003)), add(tip,(0,0,0.016)),
            0.0017, (0.48, 0.72, 0.75, 1))
        rod("glass_aperture", tip, add(tip,(0,0,0.003)), TIP_RADIUS, graphite)
        for i in range(6):
            band(f"pipette_graduation_{i}", collar, 0.0028, -0.025-i*0.007,
                 -0.0246-i*0.007, graphite)
        band("pipette_end", collar, 0.0048, -0.018, -0.010, chrome)
        band("pipette_collar", collar, 0.010, -0.012, 0.015, graphite)
        band("pipette_collar_band", collar, 0.0106, -0.010, -0.006, amber)
        band("pipette_connector", collar, 0.004, 0.015, 0.029, chrome)

        # Soft tubing is drawn as a routed curve; its tension is not simulated.
        start, end = add(collar,(0,0,0.029)), add(bottle,(0,0,0.102))
        c1 = add(start,(0.018,0.104,0.09))
        c2 = add(end,(0.105,0.032,0.043))
        prev = start
        for i in range(1, 19):
            t = i / 18
            q = tuple((1-t)**3*start[k]+3*t*(1-t)**2*c1[k]+3*t*t*(1-t)*c2[k]+t**3*end[k]
                      for k in range(3))
            rod(f"tube_{i}", prev,q, 0.0024, (0.19,0.30,0.32,1), "capsule")
            prev = q
        return out

    def _surface_polygon(self, surface_z):
        # At a fixed world z the dish wall cuts an ellipse. Clip it against
        # the floor plane in dish coordinates to leave only the pooled side.
        c = math.cos(math.radians(self.dish_tilt_deg))
        s = math.sin(math.radians(self.dish_tilt_deg))
        h = surface_z - self.dish_pos[2]
        pts = [(DISH_RADIUS*math.cos(i*math.tau/64), DISH_RADIUS*math.sin(i*math.tau/64))
               for i in range(64)]
        clipped = []
        for i, p in enumerate(pts):
            q = pts[(i+1)%len(pts)]
            a, b = h+s*p[0], h+s*q[0]
            if a >= 0:
                clipped.append(p)
            if (a >= 0) != (b >= 0):
                t = a / (a-b)
                clipped.append((p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])))
        return [add(self.dish_pos, rotate_y((x,y,(h+s*x)/c),self.dish_tilt_deg))
                for x,y in clipped]

    def _surface_height(self, ml):
        c = math.cos(math.radians(self.dish_tilt_deg))
        s = math.sin(math.radians(self.dish_tilt_deg))
        dx = 2 * DISH_RADIUS / 64
        strips = [(-DISH_RADIUS + (i+0.5)*dx) for i in range(64)]
        weights = [2*math.sqrt(max(0., DISH_RADIUS**2-x*x))*dx for x in strips]
        low, high = -abs(s)*DISH_RADIUS, abs(s)*DISH_RADIUS + WALL_HEIGHT*c
        for _ in range(28):
            h = (low+high)/2
            volume = sum(w * max(0., (h+s*x)/c) for x,w in zip(strips,weights))
            if volume < ml*1e-6:
                low = h
            else:
                high = h
        return self.dish_pos[2] + (low+high)/2
