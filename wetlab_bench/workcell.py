"""The agar-pouring workcell: bench, one lidded dish, a flask of molten agar, a flame and two arms.

One ``Workcell`` is one episode. A policy calls ``step(action)`` at 50 Hz; physics runs at 500 Hz.
The liquid model and the labware are the ones the rest of the repository uses; the arms come from
``wetlab_bench.robots``. Sterility rules are checked every control step by ``wetlab_bench.rules``.

Frames: bench frame = world frame, origin on the bench top at the middle of the near edge, +X away
from the viewer, +Y to the left, +Z up.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from wetlab_arena.spec import ML, ProtocolSpec, WetlabSpec
from wetlab_bench import labware
from wetlab_bench.robots import BODIES, VEE, WIDE, Arm, attach_arm
from wetlab_bench.rules import RuleMonitor, RuleSpec

CONTROL_DT, TIMESTEP = 0.02, 0.002
# The physics version every published number was made with. Contact and actuator behaviour differ
# between MuJoCo releases: on 4.1.0 the scripted reference keeps the dish open 8 s instead of 4.6 s.
VERIFIED_MUJOCO = "3.12.0"
if mujoco.__version__ != VERIFIED_MUJOCO:
    import warnings

    warnings.warn(f"wetlab_bench is verified with mujoco=={VERIFIED_MUJOCO}; this is {mujoco.__version__}, and results will not match the published ones.", stacklevel=2)
SETTLE_S = 0.5
# What the cameras see around the bench. "plain" is an empty sky and a grid on the bench top. "lab" is
# six path-traced pictures of the lab room (made in Isaac Sim from NVIDIA's SimReady assets), seen
# from the task bench, as the far background. Pictures only: nothing that is simulated differs.
BACKDROPS = {"plain": None, "lab": Path(__file__).resolve().parent / "backdrops" / "lab"}
DEFAULT_BACKDROP = "lab"  # the eval branch: the lab room around the bench; main has "plain"
JOINT_SPEED_RAD_S = np.array(BODIES["panda"].speed_rad_s)  # the Panda's published limits; each arm carries its own in ``Arm.speed``


@dataclass(frozen=True)
class CellLayout:
    bench_size: tuple = (0.90, 1.60, 0.04)
    dish_xy: tuple = (0.34, 0.0)
    flame_xy: tuple = (0.262, 0.0)
    flask_xy: tuple = (0.50, 0.0)
    pour_base: tuple = (0.14, -0.55, 30.0)  # x, y, yaw in degrees
    lid_base: tuple = (0.34, 0.60, -90.0)
    jitter_m: float = 0.003  # the dish and the flask start within this of their nominal places


def _xyzw(quat_wxyz) -> list:
    return [float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]), float(quat_wxyz[0])]


def quat_from_matrix(matrix) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix, dtype=float).reshape(9))
    return quat


class Workcell:
    def __init__(self, seed: int = 0, layout: CellLayout | None = None, rules: RuleSpec | None = None, agar_ml: float = 150.0, tips: dict | None = None, robot: str = "panda", backdrop: str | None = None):
        """``backdrop`` is what the cameras see around the bench: "plain" or "lab" (see ``BACKDROPS``).
        It changes pictures only; the physics and the rules are the same. Default: ``WETLAB_BACKDROP``, else ``DEFAULT_BACKDROP``."""
        import torch

        from wetlab_arena.physics.liquid_sim import LiquidSim

        self._torch = torch
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.layout = layout or CellLayout()
        self.spec = WetlabSpec(protocol=ProtocolSpec(num_plain_plates=1, num_additive_plates=0, agar_volume_ml=agar_ml))
        jitter = lambda xy: (float(xy[0] + self.rng.uniform(-1, 1) * self.layout.jitter_m), float(xy[1] + self.rng.uniform(-1, 1) * self.layout.jitter_m))  # noqa: E731
        self.dish_xy, self.flask_xy, self.flame_xy = jitter(self.layout.dish_xy), jitter(self.layout.flask_xy), tuple(self.layout.flame_xy)
        scene = labware.SceneLayout(bench_size=self.layout.bench_size, dishes=(labware.DishStart(0, self.dish_xy),), flask_xy=self.flask_xy, lamp_xy=self.flame_xy)
        self.scene = scene
        self.backdrop = backdrop or os.environ.get("WETLAB_BACKDROP") or DEFAULT_BACKDROP
        if self.backdrop not in BACKDROPS:
            raise ValueError(f"no backdrop {self.backdrop!r}; there are {sorted(BACKDROPS)}")
        folder = BACKDROPS[self.backdrop]
        if folder is not None and not all((folder / f"{face}.png").is_file() for face in labware.SKY_FACES):
            raise FileNotFoundError(f"the pictures of the {self.backdrop!r} backdrop are missing from {folder}")
        mjspec = mujoco.MjSpec.from_string(labware.scene_xml(self.spec, scene, timestep=TIMESTEP, backdrop=None if folder is None else str(folder)))
        tips = {"pour": VEE, "lid": WIDE, **(tips or {})}
        self.robot = BODIES[robot]
        attach_arm(mjspec, "pour", (*self.layout.pour_base[:2], 0.0), self.layout.pour_base[2], tips["pour"], self.robot)
        attach_arm(mjspec, "lid", (*self.layout.lid_base[:2], 0.0), self.layout.lid_base[2], tips["lid"], self.robot)
        self.model = m = mjspec.compile()
        self.data = mujoco.MjData(m)
        self.plan = mujoco.MjData(m)
        self.arms = {"pour": Arm(m, "pour", tips["pour"], self.robot), "lid": Arm(m, "lid", tips["lid"], self.robot)}
        self.base_body, self.lid_body, self.flask_body = m.body(labware.base_name(0)).id, m.body(labware.lid_name(0)).id, m.body("flask").id
        self.lamp_body = m.body("alcohol_lamp").id
        self.flask_contents = m.body(labware.contents_name("flask")).id
        self.base_contents = m.body(labware.contents_name(labware.base_name(0))).id
        self.agar_geom = m.geom(labware.base_name(0) + "_agar").id
        self.geom_owner = [self._owner(g) for g in range(m.ngeom)]
        self.time = 0.0
        self.q_cmd = {name: arm.HOME.copy() for name, arm in self.arms.items()}
        self.grip_cmd = {name: 0.04 for name in self.arms}
        self.liquid = LiquidSim(self.spec, 1, seed=int(self.rng.integers(1 << 30)))
        self.liquid.flask_volume *= float(1 + self.rng.uniform(-0.03, 0.03))
        self._previous_state = None
        self._flask_ml_written, self._dish_ml_written = None, 0.0
        self.contacts: dict = {}
        self._renderers: dict = {}
        self.images: tuple = ()  # cameras to add to every observation, as (name, (height, width))
        self.rules = RuleMonitor(rules or RuleSpec(), self)

    # -- set-up ------------------------------------------------------------------------------------

    def _owner(self, geom: int) -> tuple:
        body = int(self.model.geom_bodyid[geom])
        name = self.model.body(body).name
        for arm in ("pour", "lid"):
            if name.startswith(arm + "/"):
                return ("robot", arm, "finger" in name)
        if body == self.base_body:
            return ("base",)
        if body == self.lid_body:
            return ("lid",)
        if body == self.flask_body:
            return ("flask",)
        if body == self.lamp_body:
            return ("lamp",)
        return ("world",)

    def place_arms(self, poses: dict, grips: dict | None = None, paths: dict | None = None) -> None:
        """Put the arms at tool poses ``{arm: (pos, quat)}`` before the episode starts, then let the scene settle.

        ``paths`` may give each arm the tool poses it will need later, so that a posture is chosen from which they can all be reached.
        """
        for name, (pos, quat) in poses.items():
            arm = self.arms[name]
            q = arm.find(self.plan, pos, quat, np.random.default_rng(1), (paths or {}).get(name, ()))
            arm.rest = q.copy()
            self.q_cmd[name] = q
            self.data.qpos[arm.qadr] = q
            self.data.ctrl[arm.actuators] = q
            grip = (grips or {}).get(name, 0.04)
            self.grip_cmd[name] = grip
            for adr in arm.fingers:
                self.data.qpos[adr] = grip
            self.data.ctrl[arm.gripper] = grip
        mujoco.mj_forward(self.model, self.data)
        for _ in range(round(SETTLE_S / TIMESTEP)):
            mujoco.mj_step(self.model, self.data)
        self._scan_contacts()
        self._step_liquid()
        self.rules.begin()

    # -- state -------------------------------------------------------------------------------------

    def pos(self, body: int) -> np.ndarray:
        return self.data.xpos[body].copy()

    def axis(self, body: int) -> np.ndarray:
        return self.data.xmat[body].reshape(3, 3)[:, 2].copy()

    def tilt_deg(self, body: int) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, float(self.axis(body)[2])))))

    def speed(self, body: int) -> float:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        return float(np.linalg.norm(velocity[3:]))

    @property
    def dish_ml(self) -> float:
        return float(self.liquid.dish_volume[0, 0]) / ML

    @property
    def flask_ml(self) -> float:
        return float(self.liquid.flask_volume[0]) / ML

    @property
    def spilled_ml(self) -> float:
        return float(self.liquid.total_spill[0]) / ML

    @property
    def flow_ml_s(self) -> float:
        return float(self.liquid.flow_rate[0]) / ML

    @property
    def lid_seated(self) -> bool:
        return bool(self.liquid.lid_seated[0, 0])

    def flask_lip(self) -> np.ndarray:
        """The lowest point of the flask rim: where a stream leaves."""
        flask = self.spec.flask
        axis = self.axis(self.flask_body)
        mouth = self.pos(self.flask_body) + axis * flask.height_m
        down = np.array([0.0, 0.0, -1.0]) - axis * (-axis[2])
        norm = np.linalg.norm(down)
        return mouth if norm < 1e-6 else mouth + down / norm * flask.neck_inner_radius_m

    # -- cameras -----------------------------------------------------------------------------------

    CAMERAS = ("front", "top", "wrist_pour", "wrist_lid")

    def render(self, camera: str = "front", size: tuple = (224, 224)) -> np.ndarray:
        """An RGB picture (height, width, 3) from one of ``CAMERAS``. Needs an OpenGL context (``MUJOCO_GL=egl`` on a headless machine)."""
        height, width = size
        renderer = self._renderers.get((height, width))
        if renderer is None:
            renderer = self._renderers[(height, width)] = mujoco.Renderer(self.model, height=height, width=width)
        if camera.startswith("wrist_"):
            renderer.update_scene(self.data, self.model.camera(f"{camera[6:]}/wrist").id)
        else:
            view = mujoco.MjvCamera()
            view.type = mujoco.mjtCamera.mjCAMERA_FREE
            dx, dy = self.layout.dish_xy
            if camera == "front":
                view.lookat[:], view.distance, view.azimuth, view.elevation = (dx + 0.06, dy, 0.06), 0.9, 15.0, -40.0
            elif camera == "top":
                view.lookat[:], view.distance, view.azimuth, view.elevation = (dx + 0.04, dy, 0.0), 0.75, 0.0, -89.0
            else:
                raise ValueError(f"no camera {camera!r}; there are {self.CAMERAS}")
            renderer.update_scene(self.data, view)
        return renderer.render().copy()

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}

    # -- an episode from the outside ---------------------------------------------------------------

    def start(self) -> dict:
        """Put both arms in the standard start posture and return the first observation.

        The pour arm's open V fingertips are level with the flask's neck, 10 cm to its right (-Y), hand horizontal.
        The lid arm's open pads are 12 cm above the dish, hand pointing down.
        """
        from wetlab_bench.scripted import VARIANTS, Scripted

        self.place_arms(*Scripted(self, VARIANTS["pass"]).start_poses())
        return self.observe()

    def finish(self, stand_s: float = 8.0, recorder=None, script=None) -> dict:
        """Hold the arms still while the plate stands (molten agar goes on spreading for a few seconds), then judge it."""
        for k in range(round(stand_s / CONTROL_DT)):
            self.step({})
            if recorder is not None and k < round(2.0 / CONTROL_DT):
                recorder.capture(self, script)
        return self.rules.report()

    def observe(self) -> dict:
        """What a policy may read. ``objects`` and ``liquid`` are privileged simulator state (the scripted reference uses them)."""
        d = self.data
        arms = {}
        for name, arm in self.arms.items():
            pos, quat = arm.tcp(d)
            arms[name] = {"q": d.qpos[arm.qadr].copy(), "tool_pos": pos, "tool_quat": quat, "opening": arm.opening(d)}
        pose = lambda body: {"pos": self.pos(body), "quat": d.xquat[body].copy(), "up": self.axis(body)}  # noqa: E731
        observation = {
            "t": self.time,
            "arms": arms,
            "objects": {"dish_base": pose(self.base_body), "dish_lid": pose(self.lid_body), "flask": pose(self.flask_body), "flame": np.array([*self.flame_xy, labware.LAMP_HEIGHT_M])},
            "liquid": {"dish_ml": self.dish_ml, "flask_ml": self.flask_ml, "spilled_ml": self.spilled_ml, "flow_ml_s": self.flow_ml_s},
            "lid_seated": self.lid_seated,
        }
        if self.images:
            observation["images"] = {name: self.render(name, size) for name, size in self.images}
        return observation

    # -- stepping ----------------------------------------------------------------------------------

    def step(self, action: dict) -> dict:
        """Advance one control period. ``action`` maps an arm to ``{"pos", "quat", "grip"}`` (tool pose in the
        bench frame, finger travel in metres) or to ``{"q", "grip"}`` (seven joint angles)."""
        m, d = self.model, self.data
        steps = round(CONTROL_DT / TIMESTEP)
        targets = {}
        for name, arm in self.arms.items():
            command = action.get(name) or {}
            q_before = self.q_cmd[name]
            if "q" in command:
                wanted = np.clip(np.asarray(command["q"], dtype=float), arm.low, arm.high)
            elif "pos" in command:
                wanted = arm.solve(self.plan, q_before, command["pos"], command["quat"], iterations=3)
            else:
                wanted = q_before
            limit = arm.speed * CONTROL_DT
            q_after = q_before + np.clip(wanted - q_before, -limit, limit)
            targets[name] = (q_before, q_after)
            self.q_cmd[name] = q_after
            if "grip" in command:
                self.grip_cmd[name] = float(np.clip(command["grip"], 0.0, 0.04))
            d.ctrl[arm.gripper] = self.grip_cmd[name]
        for k in range(steps):
            blend = (k + 1) / steps
            for name, arm in self.arms.items():
                before, after = targets[name]
                d.ctrl[arm.actuators] = before + blend * (after - before)
            mujoco.mj_step(m, d)
        self.time += CONTROL_DT
        self._scan_contacts()
        self._step_liquid()
        self.rules.update()
        return self.observe()

    def unstable(self) -> bool:
        return bool(self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(self.data.qpos)))

    def _scan_contacts(self) -> None:
        """Normal force between each pair of owners this step, as (largest single contact, sum of contacts)."""
        m, d = self.model, self.data
        found: dict = {}
        force = np.zeros(6)
        for i in range(d.ncon):
            contact = d.contact[i]
            if contact.efc_address < 0:
                continue
            a, b = self.geom_owner[contact.geom1], self.geom_owner[contact.geom2]
            if a == b:
                continue
            mujoco.mj_contactForce(m, d, i, force)
            key = (a, b) if a <= b else (b, a)
            largest, total = found.get(key, (0.0, 0.0))
            found[key] = (max(largest, float(force[0])), total + float(force[0]))
        self.contacts = found

    def touching(self, kind_a: str, kind_b: str) -> float:
        """Total contact force between two kinds of thing ("robot", "lid", "base", "flask", "lamp", "world"), 0 if apart."""
        total = 0.0
        for (a, b), (_, summed) in self.contacts.items():
            if {a[0], b[0]} == {kind_a, kind_b}:
                total += max(summed, 1e-9)
        return total

    def pressing(self) -> dict:
        """Which things press on which right now, in newtons, by name: ``{"flask + pour arm": 80.1}``."""
        names = {"base": "dish base", "lid": "dish lid", "flask": "flask", "lamp": "lamp", "world": "bench"}
        found: dict = {}
        for (a, b), (_, total) in self.contacts.items():
            key = " + ".join(sorted(f"{owner[1]} arm" if owner[0] == "robot" else names[owner[0]] for owner in (a, b)))
            found[key] = round(found.get(key, 0.0) + total, 1)
        return found

    def _scene_state(self):
        from wetlab_arena.physics.liquid_sim import SceneState

        torch, d = self._torch, self.data

        def pose(body):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            return d.xpos[body].tolist(), _xyzw(d.xquat[body]), velocity[3:].tolist()

        flask, base, lid = pose(self.flask_body), pose(self.base_body), pose(self.lid_body)
        tensor = lambda value: torch.tensor(value, dtype=torch.float32)  # noqa: E731
        return SceneState(
            flask_pos=tensor([flask[0]]),
            flask_quat=tensor([flask[1]]),
            flask_lin_vel=tensor([flask[2]]),
            additive_pos=tensor([[9.0, 8.0, 0.0]]),
            additive_quat=tensor([[0.0, 0.0, 0.0, 1.0]]),
            base_pos=tensor([[base[0]]]),
            base_quat=tensor([[base[1]]]),
            base_lin_vel=tensor([[base[2]]]),
            lid_pos=tensor([[lid[0]]]),
            lid_quat=tensor([[lid[1]]]),
            flame_pos=tensor([[self.flame_xy[0], self.flame_xy[1], labware.LAMP_HEIGHT_M]]),
            bench_z=tensor([0.0]),
        )

    def _write_contents(self, body: int, inertia) -> None:
        mass, com, ixx, izz = inertia
        self.model.body_mass[body] = mass
        self.model.body_pos[body] = (0.0, 0.0, com)
        self.model.body_inertia[body] = (ixx, ixx, izz)

    def _step_liquid(self) -> None:
        state = self._scene_state()
        self.liquid.advance(self._previous_state, state, CONTROL_DT)
        self._previous_state = state
        m, spec = self.model, self.spec
        flask_ml = self.flask_ml
        if self._flask_ml_written is None or abs(flask_ml - self._flask_ml_written) > 0.2:
            self._write_contents(self.flask_contents, labware.flask_contents_inertia(spec.flask, flask_ml))
            self._flask_ml_written = flask_ml
        dish_ml = self.dish_ml
        if abs(dish_ml - self._dish_ml_written) > 0.1:
            self._write_contents(self.base_contents, labware.dish_contents_inertia(spec.dish, dish_ml))
            self._dish_ml_written = dish_ml
            depth = max(dish_ml * ML / spec.dish.inner_area_m2, 0.0002)
            coverage = float(self.liquid.coverage[0, 0])
            m.geom_size[self.agar_geom] = (spec.dish.inner_radius_m * max(0.05, math.sqrt(coverage)), depth / 2, 0.0)
            m.geom_pos[self.agar_geom] = (0.0, 0.0, spec.dish.base_floor_m + depth / 2)
