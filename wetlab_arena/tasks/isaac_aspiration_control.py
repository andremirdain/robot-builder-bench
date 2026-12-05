"""PhysX joint control and an observation-driven reference for the aspiration station.

Construct the controller after starting Isaac Sim and authoring the station, then
call reset after the simulation starts. The action coordinates are deck-relative
metres. The left command locates the internal dish-floor centre; a right command
locates the lid origin or the pipette collar. Pinch-site offsets convert these
logical points into real hand targets. Grasping uses a PhysX fixed constraint
once the measured object tab lies between the closing fingers. Robot links and
labware are never repositioned by policy commands.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


from wetlab_arena.assets.aspiration_station import DISH, LID, LID_GRIP, PIPETTE, SPEC
from wetlab_arena.tasks.aspiration_contacts import (
    PipetteContactView, TIP_RADIUS_M, at_distal_tip, dish_contact_surface, mouth_intersects_lid_top,
)


BODIES = {'dish': DISH, 'lid': LID, 'pipette': PIPETTE}
FRANKA_ASSET = '/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd'
FINGER_DEPTH = .1034  # panda_hand origin to finger-pad midpoint
HOME_Q = np.array([0., -.53, 0., -2.25, 0., 1.74, .7854])


def check_kit_runtime(*, cameras=True):
    """Fail before loading room assets if this Kit lacks the task's required APIs."""
    from importlib import metadata
    from isaaclab_physx.physics import PhysxManager
    from omni.physics.tensors.api import ArticulationView, RigidBodyView
    from isaacsim.core.experimental.utils import stage as stage_utils
    from isaacsim.core.version import get_version
    from isaacsim.storage.native import get_assets_root_path
    from omni.physx import get_physx_simulation_interface

    version = get_version()[0]
    if not version:
        try:
            version = metadata.version('isaacsim')
        except metadata.PackageNotFoundError:
            version = 'unknown'
    required = [stage_utils.add_reference_to_stage, get_assets_root_path,
                get_physx_simulation_interface, PhysxManager.get_physics_sim_view,
                RigidBodyView.get_transforms, ArticulationView.get_jacobians,
                ArticulationView.get_dof_positions, ArticulationView.get_dof_limits,
                ArticulationView.set_dof_positions, ArticulationView.set_dof_position_targets,
                ArticulationView.set_dof_stiffnesses, ArticulationView.set_dof_dampings]
    if cameras:
        import omni.replicator.core as rep
        required.extend([rep.create.render_product, rep.AnnotatorRegistry.get_annotator])
    if not all(callable(api) for api in required):
        raise RuntimeError('An Isaac Sim robot, PhysX, or RGB camera API is unavailable')
    print(f'[startup] Isaac Sim {version} required APIs are importable (cameras={cameras})', flush=True)


def _rotation(quat_wxyz):
    return Rotation.from_quat(np.asarray(quat_wxyz)[[1, 2, 3, 0]])


def _quat(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


def _yaw_degrees(rotation):
    x = rotation.apply([1., 0., 0.])
    return math.degrees(math.atan2(x[1], x[0]))


def _upright(rotation):
    return rotation.apply([0., 0., 1.])[2] >= math.cos(math.radians(2.))


def _pose(view):
    # Native PhysX transforms contain translation followed by an XYZW quaternion.
    transform = view.get_transforms().numpy()[0]
    return transform[:3].astype(float), Rotation.from_quat(transform[3:])


def _limited(vec, cap):
    return vec * min(1., cap / max(float(np.linalg.norm(vec)), 1e-12))


def _marker(stage, root, name):
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(f'{root}/{name}')
    if not prim:
        raise RuntimeError(f'Missing station marker {root}/{name}')
    return np.array(UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default()).ExtractTranslation())


class _Franka:
    """Damped least-squares Cartesian servo over the measured PhysX Jacobian."""

    def __init__(self, stage, path, position, yaw, asset):
        from isaacsim.core.experimental.utils import stage as stage_utils
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

        # Put placement on a separate parent. The asset may already have an
        # orientation op or a variant-specific articulation-root transform.
        self.path = path + '/Panda'
        mount = UsdGeom.Xform.Define(stage, path)
        stage_utils.add_reference_to_stage(asset, path=self.path)
        robot = stage.GetPrimAtPath(self.path)
        if 'Physics' in robot.GetVariantSets().GetNames():
            robot.GetVariantSet('Physics').SetVariantSelection('physx')
        # Record actual link contacts for diagnosing a stalled reference. The
        # benchmark's pipette-tip grades still consume only tip-local contacts.
        for link in Usd.PrimRange(robot):
            if link.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr(0.)
        xf = UsdGeom.XformCommonAPI(mount)
        xf.SetTranslate(Gf.Vec3d(*position))
        xf.SetRotate(Gf.Vec3f(0., 0., yaw))

    def initialize(self, stage, physics):
        import warp as wp
        from pxr import Usd, UsdPhysics

        roots = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(self.path))
                 if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1:
            raise RuntimeError(f'Expected one articulation root under {self.path}, found {roots}')
        self.art = physics.create_articulation_view(roots[0])
        if not self.art.check() or self.art.count != 1:
            raise RuntimeError(f'PhysX did not bind a single live Franka at {roots[0]}')
        meta = self.art.shared_metatype
        self.joints = [meta.dof_names.index(f'panda_joint{i}') for i in range(1, 8)]
        self.finger = meta.dof_names.index('panda_finger_joint1')
        self.hand_id = meta.link_names.index('panda_hand')
        self.hand_path = self.art.link_paths[0][self.hand_id]
        self.hand = physics.create_rigid_body_view(self.hand_path)
        positions = self.art.get_dof_positions()
        self.targets = positions.numpy().copy()
        self.targets[0, self.joints] = HOME_Q
        self.targets[0, self.finger] = .04
        self.target_tensor = wp.array(self.targets, dtype=wp.float32, device=positions.device)
        self.row = wp.array([0], dtype=wp.int32, device=positions.device)
        self.art.set_dof_positions(self.target_tensor, self.row)
        self.art.set_dof_position_targets(self.target_tensor, self.row)
        # Gains and limits may be CPU tensors even when dynamic state is on CUDA.
        for data, setter, gain in (
            (self.art.get_dof_stiffnesses(), self.art.set_dof_stiffnesses, 850.),
            (self.art.get_dof_dampings(), self.art.set_dof_dampings, 55.),
        ):
            values = data.numpy().copy()
            values[0, self.joints] = gain
            setter(wp.array(values, dtype=wp.float32, device=data.device),
                   wp.array([0], dtype=wp.int32, device=data.device))
        limits = self.art.get_dof_limits().numpy()[0, self.joints]
        self.low, self.high = limits.T
        self.q_target = HOME_Q.copy()
        print(f'[startup] Bound {roots[0]} with {len(meta.dof_names)} DOFs and hand {self.hand_path}', flush=True)

    def tcp(self):
        pos, rot = _pose(self.hand)
        return pos + rot.apply([0., 0., FINGER_DEPTH]), rot

    def drive(self, tcp, orientation, closed, dt):
        hand_p, actual = _pose(self.hand)
        hand_target = tcp - orientation.apply([0., 0., FINGER_DEPTH])
        linear = _limited(10. * (hand_target - hand_p), .36)
        angular = _limited(9. * (orientation * actual.inv()).as_rotvec(), 1.9)
        J = self.art.get_jacobians().numpy()[0, self.hand_id - 1][:, self.joints]
        damped = J @ J.T + .035**2 * np.eye(6)
        dq = J.T @ np.linalg.solve(damped, np.r_[linear, angular])
        q = self.art.get_dof_positions().numpy()[0, self.joints]
        self.q_target = np.clip(self.q_target + np.clip(dq, -1.5, 1.5) * dt,
                                np.maximum(self.low, q - .16), np.minimum(self.high, q + .16))
        self.targets[0, self.joints] = self.q_target
        self.targets[0, self.finger] = .005 if closed else .04
        self.target_tensor.assign(self.targets)
        self.art.set_dof_position_targets(self.target_tensor, self.row)


class IsaacAspirationController:
    """Dual Frankas with dynamic dish, lid and vacuum tool on the live Kit stage."""

    def __init__(self, station, sim, device=None, seed=0, robot_asset=None):
        import omni.usd
        from isaacsim.storage.native import get_assets_root_path
        from pxr import PhysxSchema

        self.stage = omni.usd.get_context().get_stage()
        self.station, self.sim = station, sim
        self.origin = np.asarray(station.origin, dtype=float)
        if robot_asset is None:
            root = get_assets_root_path()
            if not root:
                raise RuntimeError('The NVIDIA Isaac Sim asset root is unavailable; provide robot_asset.')
            robot_asset = root.rstrip('/') + FRANKA_ASSET
        self.arms = {}
        # The elbow envelopes clear the fixed sash at these deck mounts.
        for side, x, yaw in [('left', -.49, 0.), ('right', .49, 180.)]:
            self.arms[side] = _Franka(self.stage, '/World/' + side.title() + 'Panda',
                                      self.origin + [x, -.075, 0.], yaw, robot_asset)
        self.marker = {k: _marker(self.stage, path, 'Grip') for k, path in BODIES.items()}
        self.floor = _marker(self.stage, BODIES['dish'], 'Floor')
        self.tip = _marker(self.stage, BODIES['pipette'], 'Tip')
        for path in BODIES.values():
            PhysxSchema.PhysxContactReportAPI.Apply(self.stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        self.home = np.asarray(station.dish_home) + self.floor
        self.rest = np.asarray(station.lid_rest)
        self.rack = np.asarray(station.pipette_rack)
        self.subscription = None

    def reset(self):
        from isaaclab_physx.physics import PhysxManager
        from omni.physx import get_physx_scene_query_interface, get_physx_simulation_interface

        # Isaac Lab owns this stage's live PhysX simulation and tensor backend.
        physics = PhysxManager.get_physics_sim_view()
        if physics is None or not physics.is_valid:
            raise RuntimeError('Isaac Lab has no live PhysX tensor view after simulation reset')
        self.objects = {k: physics.create_rigid_body_view(path) for k, path in BODIES.items()}
        for arm in self.arms.values():
            arm.initialize(self.stage, physics)
        filters = [LID, DISH]
        for arm in self.arms.values():
            filters.extend(arm.art.link_paths[0])
        self.native_tool_contacts = PipetteContactView(physics, PIPETTE, filters)
        self.scene_query = get_physx_scene_query_interface()
        physics.update_articulations_kinematic()
        self.held = {'left': None, 'right': None}
        self.closed = {'left': False, 'right': False}
        self.dropped = set()
        self.lid_was_parked = False
        self.contacts = []
        self.arm_contacts = {side: {} for side in self.arms}
        self.suction = False
        self.t = 0.
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contact_report)
        for _ in range(round(.35 / self.sim.get_physics_dt())):
            self.sim.step(render=False)
        self.commands = {arm: {'pos': self._logical_tcp(arm), 'grip': False} for arm in self.arms}
        return self.observe()

    def close(self):
        self.subscription = None

    def _contact_report(self, headers, data):
        """Collect actual tip contacts and recent arm contact pairs for diagnostics."""
        from pxr import PhysicsSchemaTools

        for hdr in headers:
            if not hdr.num_contact_data:
                continue
            actor0, actor1 = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (hdr.actor0, hdr.actor1)]
            collider0, collider1 = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (hdr.collider0, hdr.collider1)]
            for side, arm in self.arms.items():
                tool = BODIES.get(self.held[side])
                if actor0.startswith(arm.path + '/') or actor0 == tool:
                    link, peer = collider0, collider1
                elif actor1.startswith(arm.path + '/') or actor1 == tool:
                    link, peer = collider1, collider0
                else:
                    continue
                deepest = min((data[i] for i in range(hdr.contact_data_offset, hdr.contact_data_offset + hdr.num_contact_data)),
                              key=lambda point: point.separation)
                self.arm_contacts[side][(link, peer)] = {
                    'link_collider': link, 'other_collider': peer, 't': self.t,
                    'separation_mm': 1000 * deepest.separation, 'world_m': list(deepest.position)}
            if BODIES['pipette'] not in (actor0, actor1):
                continue
            other = collider1 if actor0 == BODIES['pipette'] else collider0
            for i in range(hdr.contact_data_offset, hdr.contact_data_offset + hdr.num_contact_data):
                point = data[i]
                if point.separation <= .0001:
                    self.contacts.append((other, np.asarray(tuple(point.position), dtype=float),
                                          tuple(point.normal), float(point.separation)))

    def _poses(self):
        return {k: _pose(v) for k,v in self.objects.items()}

    def diagnostics(self):
        """Read back PhysX arm state at the last commanded target, without advancing time."""
        arms = {}
        for side, arm in self.arms.items():
            command = self.commands[side]
            target, target_rotation = self._target(side, command)
            actual, rotation = arm.tcp()
            candidate = self.held[side] or self._candidate(side)
            object_position, object_rotation = _pose(self.objects[candidate])
            grasp_site = object_position + object_rotation.apply(self.marker[candidate])
            q = arm.art.get_dof_positions().numpy()[0]
            fingers = {name: float(q[index]) for index, name in enumerate(arm.art.shared_metatype.dof_names)
                       if name.startswith('panda_finger_joint')}
            arms[side] = {
                'logical_command': dict(command), 'held': self.held[side], 'candidate': candidate,
                'target_tcp_world_m': target.tolist(), 'measured_tcp_world_m': actual.tolist(),
                'target_wxyz': _quat(target_rotation).tolist(), 'measured_wxyz': _quat(rotation).tolist(),
                'tcp_error_mm': float(np.linalg.norm(target - actual) * 1000),
                'orientation_error_deg': float(np.degrees((target_rotation * rotation.inv()).magnitude())),
                'grasp_site_error_mm': float(np.linalg.norm(grasp_site - actual) * 1000),
                'measured_arm_joints_rad': q[arm.joints].tolist(), 'joint_targets_rad': arm.q_target.tolist(),
                'joint_limits_rad': np.column_stack((arm.low, arm.high)).tolist(),
                'measured_finger_joints_m': fingers,
                'recent_contacts': sorted((value for value in self.arm_contacts[side].values()
                                           if self.t - value['t'] < .15), key=lambda value: value['separation_mm']),
            }
            if len(fingers) == 2:
                arms[side]['finger_aperture_m'] = sum(fingers.values())
        return arms

    def _logical_tcp(self, side):
        obj = self.held[side]
        if obj:
            p, q = _pose(self.objects[obj])
            return (p - self.origin + (q.apply(self.floor) if obj == 'dish' else 0.)).tolist()
        p, _ = self.arms[side].tcp()
        return (p - self.origin - self._offset(self._candidate(side))).tolist()

    def _candidate(self, side):
        if side == 'left':
            return 'dish'
        return 'pipette' if self.lid_was_parked else 'lid'

    def _offset(self, obj):
        return self.marker[obj] - (self.floor if obj == 'dish' else 0.)

    def _target(self, side, command):
        angle = float(command.get('tilt_deg', 0.)) if side == 'left' else 0.
        object_rot = Rotation.from_euler('y', angle, degrees=True)
        target = self.origin + np.array(command['pos'])
        held = self.held[side]
        if held:
            body_p, body_rot = _pose(self.objects[held])
            tcp, hand_rot = self.arms[side].tcp()
            if held == 'lid':
                # The circular lid and its rest have no required heading. Keep
                # the lid level and centre it with the off-axis grip at the
                # measured azimuth, even if the free wrist turns during carry.
                object_rot = Rotation.from_euler('z', _yaw_degrees(body_rot), degrees=True)
            # Finite solver compliance changes the object-to-hand transform
            # under load. Apply the desired motion of the *measured object* to
            # the measured hand so the closed loop regulates the labware.
            measured_point = body_p + body_rot.apply(self.floor) if held == 'dish' else body_p
            correction = object_rot * body_rot.inv()
            return target + correction.apply(tcp - measured_point), correction * hand_rot
        # Tilt the left wrist outboard of the occupied dish and pipette.
        # Both pairs of fingers still close across Y.
        down = Rotation.from_euler('x', 180., degrees=True)
        if side == 'left':
            down = Rotation.from_euler('y', -24., degrees=True) * down
        else:
            down = Rotation.from_euler('z', 180. + command.get('yaw_deg', 0.), degrees=True) * down
        return target + object_rot.apply(self._offset(self._candidate(side))), object_rot * down

    def _grasp(self, side):
        from pxr import Gf, UsdPhysics

        arm = self.arms[side]
        obj = self._candidate(side)
        p, q = _pose(self.objects[obj])
        tcp, qr = arm.tcp()
        local_error = qr.inv().apply(p + q.apply(self.marker[obj]) - tcp)
        opening = arm.art.get_dof_positions().numpy()[0, arm.finger]
        if np.linalg.norm(local_error) > .005 or opening > .020:
            return
        # Attach at the measured relative frame, preserving the exact pre-grasp pose.
        hp, hq = _pose(arm.hand)
        joint = UsdPhysics.FixedJoint.Define(self.stage, '/World/Aspiration/' + side + '_attachment')
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateBody0Rel().SetTargets([arm.hand_path])
        joint.CreateBody1Rel().SetTargets([BODIES[obj]])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, hq.inv().apply(p - hp))))
        qw, qx, qy, qz = map(float, _quat(hq.inv() * q))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(qw, qx, qy, qz))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.))
        self.held[side] = obj

    def _release(self, side):
        obj = self.held[side]
        p, q = _pose(self.objects[obj])
        local = p - self.origin
        target = {'dish': self.home - self.floor, 'lid': self.rest, 'pipette': self.rack}[obj]
        if np.linalg.norm(local - target) > .009:
            self.dropped.add(obj)
        self.stage.RemovePrim('/World/Aspiration/' + side + '_attachment')
        self.held[side] = None
        if obj == 'lid' and np.linalg.norm(local - self.rest) < .008 and _upright(q):
            self.lid_was_parked = True

    def observe(self):
        poses = self._poses()
        dish, dq = poses['dish']
        lid, lq = poses['lid']
        tool, tq = poses['pipette']
        floor, tip = dish + dq.apply(self.floor), tool + tq.apply(self.tip)
        dish_inverse = dq.inv()
        local = dish_inverse.apply(tip - floor)
        uphill_axis = dq.apply([1., 0., 0.])
        tilt = math.degrees(math.atan2(-uphill_axis[2], math.hypot(*uphill_axis[:2])))
        evidence = []
        def record(source, surface, collider, point=None, normal=None, separation=None):
            entry = {'source': source, 'surface': surface, 'collider': collider}
            if point is not None:
                entry['point_in_dish_m'] = point.tolist()
                entry['normal_in_dish'] = normal.tolist()
                entry['separation_m'] = separation
            evidence.append(entry)

        if self.held['right'] == 'pipette':
            tool_inverse = tq.inv()
            for source, contacts in [('PhysX event', self.contacts),
                                     ('PhysX tensor', self.native_tool_contacts.points())]:
                for other, point, normal, separation in contacts:
                    if not at_distal_tip(tool_inverse.apply(point - tip)):
                        continue
                    point_local = dish_inverse.apply(point - floor)
                    normal_local = dish_inverse.apply(normal)
                    if other == DISH:
                        surface = dish_contact_surface(point_local, local, normal_local)
                    elif other == DISH + '/AspirationContacts/floor':
                        surface = dish_contact_surface(point_local, local, normal_local, 'floor')
                    elif other.startswith(DISH + '/AspirationContacts/wall_'):
                        surface = dish_contact_surface(point_local, local, normal_local, 'wall')
                    elif other.startswith(DISH + '/'):
                        surface = 'dish exterior'
                    elif other == LID or other.startswith(LID + '/'):
                        surface = 'lid'
                    elif 'panda' in other.lower():
                        surface = 'robot'
                    else:
                        surface = 'station'
                    record(source, surface, other, point_local, normal_local, separation)
            shaft_axis = tq.apply([0., 0., 1.])
            lid_inverse = lq.inv()
            if mouth_intersects_lid_top(lid_inverse.apply(tip - lid), lid_inverse.apply(shaft_axis)):
                record('lid mouth intersection', 'lid', LID)
            # Query an inscribed sphere tangent to the mouth. Static station and
            # teaching-lab colliders are independent of GPU pose readback.
            from carb import Float3
            centre = tip + shaft_axis * TIP_RADIUS_M
            def static_hit(hit):
                path = str(hit.collision)
                if (path.startswith('/World/TeachingLab/') or
                        (path.startswith('/World/Aspiration/') and
                         not any(path == body or path.startswith(body + '/') for body in BODIES.values()))):
                    record('PhysX scene query', 'station', path)
                return True
            if self.scene_query is not None:
                try:
                    self.scene_query.overlap_sphere(TIP_RADIUS_M, Float3(*map(float, centre)), static_hit, False)
                except (AttributeError, RuntimeError) as error:
                    print(f'[contacts] Static scene query unavailable: {error}', flush=True)
                    self.scene_query = None
        return {'t': self.t, 'left_pos': self._logical_tcp('left'), 'right_pos': self._logical_tcp('right'),
                'left_held': self.held['left'], 'right_held': self.held['right'],
                'left_grip': self.closed['left'], 'right_grip': self.closed['right'],
                'dish_pos': (floor-self.origin).tolist(), 'lid_pos': (lid-self.origin).tolist(),
                'lid_quat_wxyz': _quat(lq).tolist(),
                'pipette_pos': (tool-self.origin).tolist(), 'tip_pos': (tip-self.origin).tolist(),
                'dish_home': self.home.tolist(), 'lid_rest': self.rest.tolist(), 'pipette_rack': self.rack.tolist(),
                'lid_parked': self.held['right'] != 'lid' and np.linalg.norm(lid-self.origin-self.rest)<.007 and _upright(lq),
                'dish_supported': self.held['left'] is None and np.linalg.norm(floor-self.origin-self.home)<.006 and abs(tilt)<2.,
                'dish_tilt_deg': tilt, 'dish_quat_wxyz': _quat(dq).tolist(), 'tip_local': local.tolist(),
                'tip_contacts': sorted({hit['surface'] for hit in evidence}), 'tip_contact_details': evidence,
                'suction': self.suction, 'dropped': sorted(self.dropped),
                'arm_q': {k: a.art.get_dof_positions().numpy()[0, a.joints].tolist() for k,a in self.arms.items()}}

    def step(self, action, dt=.02, render=False, on_substep=None):
        h = self.sim.get_physics_dt()
        n = round(dt / h)
        if n < 1 or abs(n * h - dt) > 1e-6:
            raise ValueError('Control interval must contain an integer number of physics steps')
        self.suction = action.get('suction', self.suction)
        for side in self.arms:
            self.commands[side].update(action.get(side, {}))
        tick_contacts = set()
        for i in range(n):
            for side, arm in self.arms.items():
                cmd = self.commands[side]
                self.closed[side] = cmd['grip']
                if not self.closed[side] and self.held[side]:
                    self._release(side)
                pos, rot = self._target(side, cmd)
                arm.drive(pos, rot, self.closed[side], h)
            self.contacts.clear()
            self.sim.step(render=render and i == n - 1)
            self.t += h
            for side in self.arms:
                if self.closed[side] and self.held[side] is None:
                    self._grasp(side)
            obs = self.observe()
            tick_contacts.update(obs['tip_contacts'])
            if on_substep:
                on_substep(obs, h)
        obs['tip_contacts'] = sorted(tick_contacts)
        return obs


class IsaacReference:
    """Reference policy using only reported arm, instrument, dish and liquid state."""

    def __init__(self, variant='pass'):
        if variant not in ('pass', 'scrape', 'spill', 'tip_contact'):
            raise ValueError(f'Unknown reference variant: {variant}')
        self.variant = variant
        self.tip_speed_scale = 1.0
        self.reference_profile = "nominal"
        self.reset()

    def reset(self, info=None):
        self.sequence = None
        self.approach_command = None
        self.i = 0
        self.phase = 'start'
        self.entered = self.settled = None

    def _plan(self, obs):
        seq = []
        lh = np.asarray(obs['left_pos'])
        rh = np.asarray(obs['right_pos'])
        home = np.asarray(obs['dish_home'])
        raised = home + [0, 0, .056]
        lid = np.asarray(obs['lid_pos'])
        rest = np.asarray(obs['lid_rest'])
        rack = np.asarray(obs['pipette_rack'])
        # The glass extends 125 mm below its collar. Clear the rack's highest
        # prong before crossing its rear upright, on both pickup and return.
        above_rack = rack + [0., 0., .145]
        clear_of_rack = above_rack + [-.065, -.020, 0.]
        high = np.array([0., 0., .060])
        lpos, rpos = lh, rh
        lg = rg = vacuum = False
        tilt = 0.

        def waypoint(name, *, left=None, right=None, left_grip=None, right_grip=None,
                     angle=None, suction=None, check=None, tolerance=.0025, align_lid=False, max_correction=None):
            nonlocal lpos, rpos, lg, rg, tilt, vacuum
            if left is not None:
                lpos = left
            if right is not None:
                rpos = right
            if left_grip is not None:
                lg = left_grip
            if right_grip is not None:
                rg = right_grip
            if angle is not None:
                tilt = angle
            if suction is not None:
                vacuum = suction
            seq.append((name, lpos, rpos, lg, rg, tilt, vacuum, check, tolerance, align_lid, max_correction))

        # During release the right hand's public TCP changes from lid-centre to
        # pipette collar. Release is judged by the measured parked state alone.
        waypoint('Approach lid', right=lid + high)
        waypoint('Align with lid tab', right=lid)
        waypoint('Grasp lid', right_grip=True, check=lambda o: o['right_held'] == 'lid')
        waypoint('Lift lid', right=lid + high)
        waypoint('Carry lid to rest', right=rest + high)
        # Centre the lid before its skirt touches the rubber pads. Sliding
        # sideways after seating would fight fixture friction.
        waypoint('Align lid over rest pads', right=rest + [0., 0., .006])
        waypoint('Seat lid on rest', right=rest,
                 check=lambda o: np.linalg.norm(rest[:2] - o['lid_pos'][:2]) < .0025
                 and abs(rest[2] - o['lid_pos'][2]) < .0015 and _upright(_rotation(o['lid_quat_wxyz'])))
        def at_tab(o, height):
            return np.asarray(o['lid_pos']) + _rotation(o['lid_quat_wxyz']).apply(LID_GRIP) + [0., 0., height]
        waypoint('Release lid', right=lambda o: at_tab(o, 0.), right_grip=False,
                 check=lambda o: o['lid_parked'], align_lid=True)
        waypoint('Clear lid rest', right=lambda o: at_tab(o, .074), align_lid=True)
        waypoint('Approach pipette rack', right=rack + high)
        waypoint('Align with collar', right=rack)
        waypoint('Grasp glass pipette', right_grip=True, check=lambda o: o['right_held'] == 'pipette')
        waypoint('Raise glass pipette clear of prongs', right=above_rack)
        waypoint('Move clear of rack upright', right=clear_of_rack)
        waypoint('Approach base tab', left=home + high)
        waypoint('Align with base tab', left=home)
        waypoint('Grasp dish', left_grip=True, check=lambda o: o['left_held'] == 'dish')
        waypoint('Lift dish level', left=raised, angle=0.)
        waypoint('Tilt dish to pool media', angle=8.)
        if self.variant == 'spill':
            waypoint('Overtilt dish', angle=40.)
            waypoint('Steady dish', angle=8.)
        if self.variant == 'tip_contact':
            def at_lid(o, height):
                tool_offset = np.asarray(o['pipette_pos']) - o['tip_pos']
                return np.asarray(o['lid_pos']) + [0, 0, height] + tool_offset

            waypoint('Approach parked lid', right=lambda o: at_lid(o, .058))
            waypoint('Touch parked lid', right=lambda o: at_lid(o, .0065),
                     check=lambda o: 'lid' in o['tip_contacts'])
            waypoint('Withdraw from lid', right=lambda o: at_lid(o, .058))

        def collar_for_inlet(o, local):
            tool_offset = np.asarray(o['pipette_pos']) - o['tip_pos']
            return np.asarray(o['dish_pos']) + _rotation(o['dish_quat_wxyz']).apply(local) + tool_offset

        def downhill_direction(o):
            slope = -_rotation(o['dish_quat_wxyz']).inv().apply([0., 0., 1.])[:2]
            return slope / max(np.linalg.norm(slope), 1e-9)

        def inlet_target(x, z):
            def target(o):
                xy = x * downhill_direction(o) if fixed_rim and x == finish_edge else [x, 0.]
                return collar_for_inlet(o, [*xy, z])
            return target

        # Enter the tilted opening away from its wall. The right wrist is
        # 125 mm above the mouth; a fast move can swing the tip outside a
        # 42.75 mm-radius dish even if the collar reaches its own waypoint.
        fixed_rim = self.reference_profile == "settled-rim"
        entry = .022
        bulk_edge = SPEC.inner_radius_m - .00525
        finish_edge = SPEC.inner_radius_m - .00275
        bulk_height = .0024
        if fixed_rim:
            # Complete the lateral move while 7 mm above the floor, then stay
            # at this radial position through both suction phases.
            bulk_edge = finish_edge = SPEC.inner_radius_m - .0029
            bulk_height = .00165
        last_sample = None
        last_flow = 0.
        trim = np.zeros(3)

        def final_pool(o):
            nonlocal last_sample, last_flow, trim
            now, volume = o['t'], o['liquid']['remaining_ml']
            # Roll can shift the last pool sideways. Follow measured gravity
            # projected into the tilted dish's floor, including small yaw.
            height = min(bulk_height, .00075 + .0077 * volume)
            goal = np.r_[finish_edge * downhill_direction(o), height]
            actual = np.asarray(o['tip_local'])
            if last_sample is None or volume < last_sample[1]:
                last_flow = now
            elif volume > 0. and now - last_flow > .30:
                # When uptake stalls, correct a persistent measured tip error
                # by at most 0.6 mm/s. Bound the correction in every axis.
                dt = now - last_sample[0]
                trim = np.clip(trim + dt * np.clip(1.5 * (goal - actual), -.0006, .0006),
                               [-.001, -.001, -.0008], [.001, .001, .0008])
            last_sample = now, volume
            if actual[2] < .00065:
                trim[2] = max(trim[2], 0.)
            target = goal + trim
            if actual[2] < .00065:
                target[2] = max(target[2], .0010)
            target[:2] = _limited(target[:2], SPEC.inner_radius_m - .0023)
            return collar_for_inlet(o, target)

        def ready_for_suction(o):
            x, y, z = o['tip_local']
            return (bulk_edge - .0015 <= x <= bulk_edge + .0015 and abs(y) < .003
                    and .0014 <= z <= .0034 and not o['tip_contacts']
                    and abs(o['dish_tilt_deg'] - 8.) <= .6)

        waypoint('Move tip over dish interior', right=inlet_target(entry, .045), max_correction=.008)
        waypoint('Align above open dish', right=inlet_target(entry, .021), max_correction=.004)
        waypoint('Enter dish above the floor', right=inlet_target(entry, .007), max_correction=.0025)
        waypoint('Approach pool inside low rim', right=inlet_target(bulk_edge, .007), max_correction=.002)
        waypoint('Lower inlet into pooled media', right=inlet_target(bulk_edge, bulk_height),
                 max_correction=.0008, check=ready_for_suction)
        if self.variant == 'scrape':
            waypoint('Touch dish floor', right=inlet_target(bulk_edge, -.00030), max_correction=.0006,
                     check=lambda o: 'floor' in o['tip_contacts'] or o['tip_local'][2] <= .00025)
            waypoint('Slide tip across protected floor', right=inlet_target(.017, -.00030), max_correction=.002,
                     check=lambda o: o['tip_local'][0] < .019)
            waypoint('Lift tip above scratch', right=inlet_target(.017, .006), max_correction=.0015)
            waypoint('Return toward low rim', right=inlet_target(bulk_edge, .006), max_correction=.002)
            waypoint('Lower inlet into pooled media again', right=inlet_target(bulk_edge, bulk_height),
                     max_correction=.0008, check=ready_for_suction)
        waypoint('Aspirate pooled media', right=inlet_target(bulk_edge, bulk_height), suction=True,
                 max_correction=.0008, check=lambda o: o['liquid']['remaining_ml'] <= 1.)
        waypoint('Aspirate final pool near rim', right=final_pool,
                 max_correction=.0014, check=lambda o: o['liquid']['remaining_ml'] == 0.)
        waypoint('Turn off suction and lift clear of rim', right=inlet_target(finish_edge, .024),
                 max_correction=.002, suction=False)
        waypoint('Withdraw over dish interior', right=inlet_target(entry, .058), max_correction=.005)
        waypoint('Move tip away from dish', right=clear_of_rack)
        waypoint('Position glass pipette above rack', right=above_rack)
        waypoint('Level empty dish', angle=0.)
        waypoint('Set dish down', left=home)
        waypoint('Release dish', left_grip=False, check=lambda o: o['dish_supported'])
        waypoint('Clear dish', left=home + high)
        waypoint('Lower pipette onto rack', right=rack)
        waypoint('Release pipette', right_grip=False, check=lambda o: o['right_held'] is None)
        waypoint('Retract both arms', left=lh, right=rack + high)
        return seq

    def act(self, obs):
        if self.sequence is None:
            self.sequence = self._plan(obs)
        if self.i >= len(self.sequence):
            self.phase = 'Finished'
            return None
        name, left, right, lg, rg, tilt, suction, check, tolerance, align_lid, max_correction = self.sequence[self.i]
        self.phase = name
        right = right(obs) if callable(right) else right
        now = obs['t']
        if self.entered is None:
            self.entered = now
        left_err = np.linalg.norm(left - obs['left_pos'])
        right_err = np.linalg.norm(right - obs['right_pos'])
        angle_ok = abs(obs['dish_tilt_deg']-tilt) <= .6 or not lg
        reached = check(obs) if check else left_err < .0025 and right_err < tolerance and angle_ok
        settle_time = .22 if self.reference_profile == "settled-rim" and max_correction is not None else .09
        if reached:
            if self.settled is None:
                self.settled = now
            # A transient contact can disappear on the following control tick.
            if now - self.settled >= settle_time or name in ('Touch parked lid', 'Touch dish floor'):
                self.i += 1
                self.settled = self.entered = None
        else:
            self.settled = None
            if now - self.entered > 14.:
                raise RuntimeError(f'{name} stalled: left error {1000*left_err:.1f} mm, '
                                   f'right {1000*right_err:.1f} mm, measured tilt {obs["dish_tilt_deg"]:.2f}°, '
                                   f'left holding {obs["left_held"]}, right holding {obs["right_held"]}.')
        if max_correction is not None:
            # Bound the actual servo request, while the arrival check above
            # still uses the full desired tip displacement.
            measured = np.asarray(obs['right_pos'])
            step = max_correction * self.tip_speed_scale
            if self.reference_profile == "settled-rim":
                # Slew the setpoint by metres per second. It can converge all
                # the way to a held target despite a small steady servo lag.
                previous_t, previous = self.approach_command or (now, measured)
                right = previous + _limited(right - previous, 8. * step * (now - previous_t))
                right = measured + _limited(right - measured, max(.002, 1.5 * step))
                self.approach_command = (now, right)
            else:
                right = measured + _limited(right - measured, step)
        else:
            self.approach_command = None
        yaw = _yaw_degrees(_rotation(obs['lid_quat_wxyz'])) if align_lid else 0.
        return {'left': {'pos': left.tolist(), 'grip': lg, 'tilt_deg': tilt},
                'right': {'pos': right.tolist(), 'grip': rg, 'yaw_deg': yaw}, 'suction': suction}
