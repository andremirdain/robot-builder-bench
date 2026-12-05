"""Is the kit ready for a model that has never seen it?

What the catalogue prints is what the simulation does: every part is documented with a design that
assembles, every actuator reaches its command within its documented limits, every sensor returns the
documented fields with the documented noise, the likely mistakes get a message that names the part
and the fix, and the same submission gives the same result twice.
"""

import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_builder import cli, docs, kit
from robot_builder import verify as hardware
from robot_builder.design import load_design
from robot_builder.episode import BREAK_FORCE_N, CONTROL_DT, CRUSH_FORCE_N, WORKSPACE_HEIGHT_M, WORKSPACE_MARGIN_M, Episode
from robot_builder.evaluate import Submission, load_submission, run_episode
from robot_builder.sandbox import LoadedController
from robot_builder.tasks import TASKS, get_task

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BASE = {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}}
ARM_WITH_HAND = {"name": "arm with a hand", "parts": docs.ARM_EXAMPLE["parts"] + docs.ARM_EXTENSION}


@pytest.fixture(autouse=True)
def no_drawn_models(monkeypatch):
    monkeypatch.setenv("RBB_CAD", "0")  # looks never change physics (test_robot_builder_cad); without them a model compiles faster


def assemble(parts, name="test"):
    design, issues = load_design({"name": name, "parts": parts})
    assert design is not None and not issues, [str(i) for i in issues]
    return design


def messages(parts) -> list:
    return [str(i) for i in load_design({"name": "mistake", "parts": parts})[1]]


class Probe:
    """A controller for tests: sends what ``commands(t)`` says, keeps every observation and the
    force of every drive at every step, and stops at ``stop_s``."""

    seconds = 0.0

    def __init__(self, commands, stop_s: float, inner=None):
        self.commands = commands if callable(commands) else (lambda t: commands)
        self.stop_s, self.inner = stop_s, inner
        self.seen, self.forces, self.episode, self.info = [], [], None, None

    def setup(self, info):
        self.info = info
        if self.inner is not None:
            self.inner.setup(info)

    def step(self, obs):
        self.seen.append(obs)
        self.forces.append(np.abs(self.episode.data.actuator_force).copy())
        if self.inner is not None:
            return self.inner.step(obs)
        return {**self.commands(obs["t"]), "done": obs["t"] >= self.stop_s}

    def series(self, where: str, key: str) -> np.ndarray:
        return np.array([obs[where][key] for obs in self.seen], dtype=float)


def drive(parts, commands, stop_s: float, task: str = "t1_reach", seed: int = 0, inner=None):
    design = parts if not isinstance(parts, list) else assemble(parts)
    probe = Probe(commands, stop_s, inner)
    episode = Episode(get_task(task), design, seed, probe)
    probe.episode = episode
    assert not episode.start_issues(), [str(i) for i in episode.start_issues()]
    result = episode.run()
    return probe, result, episode


# -- the docs are what the code generates ----------------------------------------------------------


def test_committed_docs_are_what_the_code_generates_now():
    expected = {"kit.md": docs.kit_markdown() + "\n", "tasks.md": docs.tasks_markdown() + "\n", "kit.json": json.dumps(docs.kit_data(), indent=1) + "\n"}
    expected.update({f"{task.id}.md": docs.task_markdown(task) + "\n" for task in TASKS.values()})
    for name, text in expected.items():
        assert (DOCS / name).read_text() == text, f"docs/{name} is stale: run `python -m robot_builder docs`"
    assert sorted(p.name for p in DOCS.iterdir()) == sorted(expected), "a file in docs/ that `python -m robot_builder docs` does not write"


def test_every_part_type_is_documented_in_full():
    data = json.loads((DOCS / "kit.json").read_text())
    text = (DOCS / "kit.md").read_text()
    assert data["kit_version"] == kit.KIT_VERSION and f"Kit version {kit.KIT_VERSION}" in text
    assert [entry["type"] for entry in data["parts"]] == list(kit.CATALOGUE)
    for entry in data["parts"]:
        name = entry["type"]
        build = kit.build_part(name, docs._EXAMPLE_PARAMS.get(name, {}))
        assert f"### `{name}`" in text and f"| `{name}` |" in text, name
        assert entry["ports"] and [p["name"] for p in entry["ports"]] == [p.name for p in build.ports]
        assert entry["price"] == round(build.cost, 2) and entry["mass_kg"] == round(build.mass, 4)
        assert entry["price_formula"] and entry["mass_formula"] and entry["example"]["parts"]
        for key, param in kit.CATALOGUE[name].params.items():
            documented = entry["params"][key]
            if param.kind in ("float", "floats"):
                assert (documented["min"], documented["max"]) == (param.low, param.high) and documented["default"] is not None
            elif param.kind == "choice":
                assert documented["choices"] == list(param.choices) and documented["default"] == param.default
        if build.actuator is not None:
            assert entry["actuator"]["max_force"] == build.actuator.force and entry["actuator"]["command_range"] == [round(v, 5) for v in build.actuator.command]
            assert {"command", "reads", "init"} <= set(entry["controller"])
        if build.sensor is not None:
            assert {"type", "fields", "refresh", "noise"} <= set(entry["controller"])
        section = text.split(f"### `{name}`")[1].split("\n### ")[0]
        assert "Smallest design that uses it:" in section
        if build.actuator is not None or build.sensor is not None:
            assert "Controller: " in section, f"{name}: what the controller sends and reads is not stated"


def _designs_in(text: str) -> list:
    """Every fenced json block of a doc that is a whole design."""
    found = []
    for block in re.findall(r"```json\n(.*?)```", text, flags=re.S):
        try:
            value = json.loads(block)
        except ValueError:
            continue
        if isinstance(value, dict) and "parts" in value:
            found.append(value)
    return found


def test_every_design_printed_in_the_docs_passes_check():
    designs = _designs_in((DOCS / "kit.md").read_text())
    assert len(designs) >= len(kit.CATALOGUE) + 2  # one per part, the design-file example and the arm
    task = get_task("t1_reach")
    for raw in designs:
        design, issues = load_design(raw)
        assert design is not None and not issues, (raw["name"], [str(i) for i in issues])
        assert not Episode(task, design, 0).start_issues(), raw["name"]
    names = {raw["name"] for raw in designs}
    assert {f"{name} example" for name in kit.CATALOGUE} <= names and docs.ARM_EXAMPLE["name"] in names


def test_the_design_file_example_is_the_shipped_lid_lifter():
    assert docs.DESIGN_EXAMPLE == json.loads((ROOT / "reference" / "t3_lid" / "design.json").read_text())


def test_the_arm_of_the_guide_is_what_the_guide_says():
    design = assemble(docs.ARM_EXAMPLE["parts"])
    assert len(docs.ARM_EXAMPLE["parts"]) == 6 and len(design.actuators) == 3
    axis = lambda name: design.parts[name].pose[0] @ np.array(design.parts[name].build.joints[0].axis, dtype=float)  # noqa: E731
    assert axis("pan") == pytest.approx([0, 0, 1], abs=1e-9)  # mounted by its base: the axis stands on the parent face
    assert axis("shoulder") == pytest.approx([1, 0, 0], abs=1e-9)  # mounted by its side: the axis lies along the parent face
    assert axis("elbow") == pytest.approx(-axis("shoulder"), abs=1e-9)  # on b-: parallel, pointing the other way
    assert design.parts["upper"].pose[0][:, 2] == pytest.approx([0, 0, 1], abs=1e-9)  # the link stands straight up at zero
    other = [dict(p) for p in docs.ARM_EXAMPLE["parts"]]
    other[-1] = {**other[-1], "attach": {"to": "upper.b+"}}
    flipped = assemble(other)
    assert flipped.parts["elbow"].pose[0][:, 2] == pytest.approx(axis("shoulder"), abs=1e-9)  # on b+: the same way
    assert hardware.verify(docs.ARM_EXAMPLE)["verdict"] == "PASS"
    whole = assemble(ARM_WITH_HAND["parts"])
    text = (DOCS / "kit.md").read_text()
    assert f"costs ${design.cost:.2f}" in text and f"it costs ${whole.cost:.2f}" in text
    assert f"its hand is {whole.parts['hand'].pose[1][2]:.2f} m above the bench" in text


# -- one source for every number -------------------------------------------------------------------


def test_limits_quoted_in_the_docs_are_the_ones_the_simulation_uses():
    text = (DOCS / "kit.md").read_text()
    assert f"more than {CRUSH_FORCE_N:g} N cracks" in text and f"more than {BREAK_FORCE_N:g} N\n  breaks" in text
    assert f"{WORKSPACE_MARGIN_M:g} m beyond the bench edges, {WORKSPACE_HEIGHT_M:g} m above it" in text
    assert CONTROL_DT == kit.CONTROL_PERIOD_S and f"every {CONTROL_DT * 1000:g} ms of simulated time" in (DOCS / "tasks.md").read_text()
    for task in TASKS.values():
        told = docs.task_data(task)["info_task"]["labware"]
        assert (told["crush_limit_n"], told["break_limit_n"]) == (CRUSH_FORCE_N, BREAK_FORCE_N)
        assert f"| `{task.id}` | {task.title} | ${task.budget:g} | {task.time_limit_s:g} s |" in (DOCS / "tasks.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for task in TASKS.values():  # the README's own copy of the ladder
        assert f"| `{task.id}` | {task.title} | ${task.budget:g} | {task.time_limit_s:g} s |" in readme, f"README budget row of {task.id} is stale"


FORMULA_CASES = {
    "chassis": [{}, {"size": [0.3, 0.2]}],
    "plate": [{}, {"size": [0.05, 0.3]}],
    "beam": [{}, {"length": 0.55, "section": 30}, {"length": 1.0, "section": 40}],
    "arm_link": [{}, {"length": 0.4, "size": 100, "far": 64}, {"length": 0.2, "size": 50, "far": 80}, {"length": 0.3, "size": 80}],
    "tube": [{}, {"length": 0.5, "size": 100}, {"length": 0.04, "size": 50}],
    "linear_stage": [{}, {"travel": 0.8}],
    "finger_flat": [{}, {"length": 0.1, "width": 0.03}],
    "finger_vee": [{}, {"length": 0.12}],
    "finger_tactile": [{}, {"length": 0.08, "width": 0.03}],
}


def test_documented_price_and_mass_formulas_give_what_the_builders_charge():
    sized = [name for name in kit.CATALOGUE if kit.formulas(name) is not None]
    assert set(sized) == set(FORMULA_CASES) | {"printed"}
    assert set(docs.SIZED) <= set(sized)
    for name, cases in FORMULA_CASES.items():
        formulas = kit.formulas(name)
        defaults = {key: (list(p.default) if p.kind == "floats" else p.default) for key, p in kit.CATALOGUE[name].params.items()}
        for params in cases:
            build = kit.build_part(name, params)
            values = {**defaults, **params}
            assert kit.evaluate_formula(formulas["price"], values, formulas.get("tables")) == pytest.approx(build.cost, rel=1e-9), (name, params)
            assert kit.evaluate_formula(formulas["mass"], values, formulas.get("tables")) == pytest.approx(build.mass, rel=1e-4), (name, params)
    box = {"shapes": [{"type": "box", "size": [0.05, 0.04, 0.01]}], "material": "tpu"}
    formulas = kit.formulas("printed")
    build = kit.build_part("printed", box)
    assert kit.evaluate_formula(formulas["price"], {"material": "tpu", "volume_cm3": 20.0}, formulas["tables"]) == pytest.approx(build.cost)
    assert kit.evaluate_formula(formulas["mass"], {"material": "tpu", "volume_cm3": 20.0}, formulas["tables"]) == pytest.approx(build.mass)
    for name in kit.CATALOGUE:  # everything else has one price and one mass, whatever its parameters
        if kit.formulas(name) is None:
            entry = docs.part_entry(name)
            assert float(entry["price_formula"]) == entry["price"] and float(entry["mass_formula"]) == pytest.approx(entry["mass_kg"], abs=1e-4)


@pytest.mark.parametrize("ladder", [tuple(kit.SERVOS), tuple(kit.JOINTS)], ids=["servos", "joint modules"])
def test_size_ladders_are_monotonic(ladder):
    assert [name.split("_")[1] for name in ladder] == ["s", "m", "l", "xl"]
    builds = [kit.build_part(name, {}) for name in ladder]
    for small, large in zip(builds, builds[1:]):
        assert large.mass > small.mass and large.cost > small.cost
        assert large.actuator.force > small.actuator.force  # more torque
        assert large.actuator.speed <= small.actuator.speed and large.actuator.accel <= small.actuator.accel  # and no faster
        assert large.actuator.resolution <= small.actuator.resolution  # steps no coarser
        assert large.actuator.force / large.actuator.stiffness_error > small.actuator.force / small.actuator.stiffness_error  # holds stiffer
        assert large.port("horn").pos[2] > small.port("horn").pos[2]  # and is bigger
    assert [p.name for p in builds[0].ports][:3] == ["base", "side", "horn"]  # the same names mean the same faces in both families


def test_the_two_families_are_documented_side_by_side():
    text = docs.ladder_markdown()
    for name in (*kit.SERVOS, *kit.JOINTS):
        build = kit.build_part(name, {})
        assert f"| `{name}` | {build.actuator.force:g} | {build.actuator.speed:g} |" in text and f"| {build.mass * 1000:g} | ${build.cost:g} |" in text
    assert "They do not name the same torque in both" in text and text in (DOCS / "kit.md").read_text()


def test_unit_and_naming_conventions_are_stated_once_and_hold():
    text = (DOCS / "kit.md").read_text()
    assert "**Units.**" in text and "**Port names.**" in text
    degrees = {"roll", "yaw", "euler", "tilt", "range_deg", "rest_deg"}
    millimetres = {"section", "size", "far"}
    for name, part_type in kit.CATALOGUE.items():
        for key, param in part_type.params.items():
            if key.endswith("_deg") or key == "tilt":
                assert key in degrees
            if param.kind == "choice" and all(isinstance(c, int) for c in param.choices):
                assert key in millimetres, f"{name}.{key}: a size in millimetres the units paragraph does not name"
    for key in degrees | millimetres:
        assert f"`{key}`" in text.split("## The design file")[0]
    for name in kit.CATALOGUE:  # port naming: every part that can be attached has `base`; faces by normal carry the sign first
        ports = [p.name for p in kit.build_part(name, docs._EXAMPLE_PARAMS.get(name, {})).ports]
        assert "base" in ports or name == "chassis"
        assert all(re.fullmatch(r"[a-z_]+|[+-][xy]|[ab][+-]", port) for port in ports), (name, ports)


# -- every actuator, driven in an episode ------------------------------------------------------------

ROTARY = [*kit.SERVOS, *kit.JOINTS, "turntable"]


def _profile_time(distance: float, speed: float, accel: float) -> float:
    """Time of a trapezoidal move: the documented speed and acceleration limits."""
    if distance >= speed * speed / accel:
        return distance / speed + speed / accel
    return 2.0 * math.sqrt(distance / accel)


@pytest.mark.parametrize("name", [*ROTARY, "linear_stage"])
def test_position_drive_reaches_its_command_within_its_documented_limits(name):
    spec = kit.build_part(name, {}).actuator
    output = "top" if name == "turntable" else "carriage" if name == "linear_stage" else "horn"
    parts = [BASE, {"id": "drive", "type": name, "attach": {"to": "base.top"}}, {"id": "load", "type": "beam", "length": 0.08, "attach": {"to": f"drive.{output}"}}]
    target = 0.15 if name == "linear_stage" else 1.2
    wanted = round(target / spec.resolution) * spec.resolution
    ideal = _profile_time(target, spec.speed, spec.accel)
    probe, result, episode = drive(parts, {"drive": target}, ideal + 0.8)
    reading = probe.series("joints", "drive")
    tolerance = 2 * spec.resolution + 0.02 * spec.stiffness_error  # two steps, and what friction leaves of the error band
    assert reading[0] == 0.0 and reading[-1] == pytest.approx(wanted, abs=tolerance), "it arrives and stays"
    arrived = float(np.argmax(np.abs(reading - wanted) <= tolerance)) * CONTROL_DT
    assert ideal - 0.05 <= arrived <= ideal + 0.25, f"arrived after {arrived:.2f} s; its speed and acceleration limits give {ideal:.2f} s"
    assert np.abs(np.diff(reading)).max() / CONTROL_DT <= spec.speed * 1.03 + spec.resolution / CONTROL_DT, "never faster than its rated speed"
    assert np.max(probe.forces) <= spec.force + 1e-9, "never more than its rated force"
    steps = reading / spec.resolution
    assert np.abs(steps - np.round(steps)).max() < 1e-6, "the reading comes in steps of its resolution"
    assert result.ended == "controller_done" and not result.events
    entry = docs.part_entry(name)["actuator"]
    assert (entry["max_force"], entry["max_speed"], entry["max_accel"], entry["resolution"]) == (spec.force, spec.speed, spec.accel, spec.resolution)


@pytest.mark.parametrize("name", [*kit.SERVOS, *kit.JOINTS, "linear_stage"])
def test_command_beyond_the_range_is_held_at_the_limit_and_reported(name):
    spec = kit.build_part(name, {}).actuator
    low, high = spec.command
    parts = [BASE, {"id": "drive", "type": name, "attach": {"to": "base.top"}}]
    probe, result, _ = drive(parts, {"drive": 99.0}, _profile_time(high, spec.speed, spec.accel) + 0.6)
    assert probe.series("joints", "drive")[-1] == pytest.approx(high, abs=2 * spec.resolution + 0.02 * spec.stiffness_error)
    clipped = [e for e in result.events if e["event"] == "command_clipped"]
    assert len(clipped) == 1 and "`drive`" in clipped[0]["detail"] and f"{low:g} to {high:g}" in clipped[0]["detail"]


@pytest.mark.parametrize("name", list(kit.GRIPPERS))
def test_gripper_closes_to_the_commanded_gap(name):
    spec = kit.build_part(name, {}).actuator
    low, high = spec.command
    target = low + 0.4 * (high - low)
    parts = [BASE, {"id": "hand", "type": name, "attach": {"to": "base.top"}}, {"id": "fl", "type": "finger_flat", "attach": {"to": "hand.jaw_l"}}, {"id": "fr", "type": "finger_flat", "attach": {"to": "hand.jaw_r"}}]
    ideal = _profile_time(high - target, spec.speed, spec.accel)
    probe, result, episode = drive(parts, {"hand": target}, ideal + 0.8)
    gap = probe.series("joints", "hand")
    assert gap[0] == pytest.approx(high, abs=2 * spec.resolution), "a gripper starts fully open"
    assert gap[-1] == pytest.approx(target, abs=3 * spec.resolution)
    assert np.abs(np.diff(gap)).max() / CONTROL_DT <= spec.speed * 1.05 + spec.resolution / CONTROL_DT
    assert np.max(probe.forces) <= spec.force + 1e-9, "each jaw pushes with no more than the rated force"
    pads = [episode.data.geom_xpos[episode.model.geom(f"r:{finger}/1").id] for finger in ("fl", "fr")]
    assert float(np.linalg.norm(pads[0] - pads[1])) == pytest.approx(target + 0.002, abs=0.0015), "the encoder is the gap between the pad faces (pads are 2 mm thick)"


def _rover(mirrored: bool = False) -> list:
    left = {"id": "left", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, -0.05]}}
    if mirrored:
        left["attach"]["roll"] = 180
    return [
        {"id": "deck", "type": "chassis", "size": [0.24, 0.16], "mount": {"xy": [0.6, 0.0], "yaw": 0}},
        left,
        {"id": "right", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, 0.05]}},
        {"id": "front", "type": "caster", "attach": {"to": "deck.under", "offset": [0.1, 0.0]}},
        {"id": "rear", "type": "caster", "attach": {"to": "deck.under", "offset": [-0.1, 0.0]}},
    ]


@pytest.mark.parametrize("mirrored", [False, True], ids=["both at roll 0", "one turned by roll 180"])
def test_wheel_drive_turns_at_the_commanded_speed_and_moves_the_machine_as_documented(mirrored):
    spec = kit.build_part("wheel_drive", {}).actuator
    speed = 5.0
    commands = {"left": -speed if mirrored else speed, "right": speed}
    probe, result, episode = drive(_rover(mirrored), commands, 1.2)
    wheel = probe.series("joints", "right")
    assert abs(wheel[1]) <= spec.accel * 2 * CONTROL_DT + 0.2, "the wheel speed ramps at its documented rate"
    assert np.mean(wheel[-25:]) == pytest.approx(speed, rel=0.05), "it reaches the commanded speed"
    assert np.abs(wheel).max() <= spec.command[1] + 1e-9 and np.max(probe.forces) <= spec.force + 1e-9
    deck = episode.model.body("r:deck.body").id
    start = episode.data.xpos[deck].copy()
    episode._physics(round(1.0 / episode.model.opt.timestep))
    moved = episode.data.xpos[deck] - start
    assert moved[0] == pytest.approx(-speed * kit.WHEEL_RADIUS_M, rel=0.08), "a positive speed drives towards the part's -X at wheel radius x wheel speed"
    assert abs(moved[1]) < 0.02 and episode.data.xmat[deck].reshape(3, 3)[2, 2] > 0.999, "straight and level"
    note = kit.CATALOGUE["wheel_drive"].notes
    assert "towards the part's -X" in note and "roll 180" in note and "opposite sign" in note


def test_vacuum_cup_reads_one_while_it_holds_the_lid():
    name = "t3_lid"
    design = assemble(json.loads((ROOT / "reference" / name / "design.json").read_text())["parts"])
    inner = LoadedController((ROOT / "reference" / name / "controller.py").read_text())
    probe, result, _ = drive(design, {}, 0.0, task=name, inner=inner)
    assert result.score == pytest.approx(1.0) and result.success
    sealed = next(e["t"] for e in result.events if e["event"] == "sealed")
    released = next(e["t"] for e in result.events if e["event"] == "released")
    cup = {round(obs["t"], 2): obs["joints"]["cup"] for obs in probe.seen}
    assert set(cup.values()) == {0.0, 1.0}
    assert all(value == (1.0 if sealed < t <= released else 0.0) for t, value in cup.items() if abs(t - sealed) > 0.03 and abs(t - released) > 0.03)


def test_a_joint_too_weak_for_its_load_sags_and_verify_says_so():
    """Torque limits are enforced: the same arm holds on a joint module that verify passes and drops on one it fails."""

    def arm(shoulder: str) -> list:
        return [
            BASE,
            {"id": "post", "type": "beam", "section": 40, "length": 0.3, "attach": {"to": "base.top"}},
            {"id": "shoulder", "type": shoulder, "attach": {"to": "post.end", "with": "side"}},
            {"id": "boom", "type": "beam", "section": 40, "length": 0.5, "attach": {"to": "shoulder.horn", "with": "-x", "roll": 90}},  # level, held at its middle
            {"id": "weight", "type": "beam", "section": 40, "length": 0.4, "attach": {"to": "boom.end"}},  # 0.64 kg, 0.45 m out
        ]

    outcome = {}
    for shoulder in ("servo_s", "joint_l"):
        design = assemble(arm(shoulder))
        check = hardware.verify(design.source, poses=0)["checks"]["joints"]["rows"][0]
        probe, result, _ = drive(design, {"shoulder": 0.0}, 1.5)
        outcome[shoulder] = (check, abs(probe.series("joints", "shoulder")[-1]), np.max(probe.forces))
    weak, strong = outcome["servo_s"], outcome["joint_l"]
    assert weak[0]["status"] == "FAIL" and weak[0]["start"] > weak[0]["limit"] == kit.SERVOS["servo_s"][4]
    assert weak[1] > 0.4 and weak[2] == pytest.approx(weak[0]["limit"], abs=1e-6), "it drops until the weight lies on the bench, pushing with all it has"
    assert strong[0]["status"] == "PASS" and strong[1] < math.radians(0.5) and strong[2] == pytest.approx(strong[0]["start"], rel=0.03), "it holds, with the torque verify computed"


# -- a machine of joint modules in a scored episode -----------------------------------------------------

ARM_CONTROLLER = """
import math
POSE = {"pan": 0.6, "shoulder": 0.5, "elbow": 0.9, "wrist": -0.4, "hand": 0.03}
def step(obs):
    reached = all(abs(obs["joints"][name] - value) < 0.01 for name, value in POSE.items())
    return {**POSE, "done": reached and obs["t"] > 1.0}
"""


def test_joint_module_arm_runs_a_scored_episode_and_reaches_its_pose(tmp_path):
    (tmp_path / "design.json").write_text(json.dumps(ARM_WITH_HAND))
    (tmp_path / "controller.py").write_text(ARM_CONTROLLER)
    task = get_task("t6_plate")  # the first task whose budget the arm with a hand fits
    submission = load_submission(tmp_path / "design.json", tmp_path / "controller.py")
    assert submission.design.cost <= task.budget
    result, rung, reasons = run_episode(submission, task, 0)
    assert rung == 6 and not reasons and result.ended == "controller_done", (rung, reasons, result.events)
    assert result.sim_seconds < 5.0 and not result.events
    final = result.trace[-1]["joints"]
    for name, value in {"pan": 0.6, "shoulder": 0.5, "elbow": 0.9, "wrist": -0.4, "hand": 0.03}.items():
        assert final[name]["at"] == pytest.approx(value, abs=0.011)


def test_verify_and_the_simulation_use_the_same_mass_and_torque_limits():
    design = assemble(ARM_WITH_HAND["parts"])
    checked = hardware.verify(ARM_WITH_HAND, payload_kg=0.35)
    episode = Episode(get_task("t6_plate"), design, 0)
    model = episode.model
    robot_mass = sum(float(model.body_mass[b]) for b in range(model.nbody) if model.body(b).name.startswith("r:"))
    assert robot_mass == pytest.approx(design.mass, rel=1e-6) and checked["mass_kg"] == pytest.approx(design.mass, rel=1e-4)
    assert design.mass == pytest.approx(sum(part.build.mass for part in design.parts.values()))
    rows = {row["joint"]: row for row in checked["checks"]["joints"]["rows"]}
    for part in design.actuators:
        spec = part.build.actuator
        for name in episode.compiled.actuators[part.id].mj_actuators:
            simulated = float(np.abs(model.actuator_forcerange[model.actuator(name).id]).min())
            joint = name[2:]
            assert simulated == spec.force, f"{joint}: the simulation limits it to {simulated}, the kit says {spec.force}"
            row = rows.get(joint) or rows[part.id]
            assert row["limit"] == spec.force and row["type"] == part.type
        assert docs.part_entry(part.type)["actuator"]["max_force"] == spec.force


# -- every sensor ------------------------------------------------------------------------------------

POST = [{"id": "far", "type": "base_plate", "mount": {"xy": [0.42, 0.0], "yaw": 0}}, {"id": "wall", "type": "beam", "section": 40, "length": 0.3, "attach": {"to": "far.top"}}]
MAST = [BASE, {"id": "mast", "type": "beam", "length": 0.15, "attach": {"to": "base.top"}}]
SENSOR_SCENES = {
    "load_cell": [BASE, {"id": "s", "type": "load_cell", "attach": {"to": "base.top"}}, {"id": "load", "type": "beam", "section": 40, "length": 0.2, "attach": {"to": "s.out"}}],
    "force_torque": [BASE, {"id": "s", "type": "force_torque", "attach": {"to": "base.top"}}, {"id": "load", "type": "beam", "section": 40, "length": 0.2, "attach": {"to": "s.out"}}],
    "scale": [{"id": "s", "type": "scale", "mount": {"xy": [0.3, 0.0], "yaw": 0}}],
    "distance": [*MAST, {"id": "s", "type": "distance", "attach": {"to": "mast.+x"}}, *POST],
    "level": [*MAST, {"id": "s", "type": "level", "attach": {"to": "mast.+x"}}, *POST],
    "bumper": [BASE, {"id": "s", "type": "bumper", "attach": {"to": "base.top"}}],
    "lidar": [BASE, {"id": "s", "type": "lidar", "attach": {"to": "base.top"}}, *POST],
    "depth_camera": [BASE, {"id": "s", "type": "depth_camera", "tilt": 90, "attach": {"to": "base.top"}}, *POST],
    "imu": [BASE, {"id": "s", "type": "imu", "attach": {"to": "base.top"}}],
    "finger_tactile": [BASE, {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}}, {"id": "s", "type": "finger_tactile", "attach": {"to": "hand.jaw_l"}}],
    # On the +x face of a mast, 0.35 m up, turned so that its tilt points down: it looks at the dish from 45 degrees above.
    "camera": [{"id": "base", "type": "base_plate", "mount": {"xy": [0.1, 0.0], "yaw": 0}}, {"id": "mast", "type": "beam", "length": 0.4, "attach": {"to": "base.top"}}, {"id": "s", "type": "camera", "tilt": 45, "attach": {"to": "mast.+x", "offset": [0.15, 0.0], "roll": 180}}],
}


def _spread(values) -> float:
    return float(np.std(np.asarray(values, dtype=float), axis=0, ddof=1).mean())


@pytest.mark.parametrize("name", list(SENSOR_SCENES))
def test_sensor_returns_the_documented_fields_units_and_noise(name):
    build = kit.build_part(name, {"tilt": 90} if name == "depth_camera" else {})
    carried = (0.32 + build.groups.get("out", 0.0)) * 9.81  # the 0.32 kg post and the sensor's own load-side half
    documented = kit.sensor_reading(build.sensor.kind, build.sensor.params)
    assert docs.part_entry(name)["controller"]["fields"] == kit.sensor_reading(build.sensor.kind, kit.build_part(name, {}).sensor.params)["fields"]
    probe, result, episode = drive(SENSOR_SCENES[name], {}, 4.0, task="t3_lid" if name == "camera" else "t1_reach")
    readings = [obs["sensors"]["s"] for obs in probe.seen[10:]]
    assert all(set(obs["sensors"]) == {"s"} for obs in probe.seen), "one reading per sensor in the design, under its part id"
    sigma = documented["sigma"]
    if documented["type"] == "number":
        assert all(isinstance(r, (int, float)) and not isinstance(r, bool) for r in readings)
    else:
        assert all(list(r) == list(documented["fields"]) for r in readings), "exactly the documented keys"
    if name == "load_cell":
        assert np.mean(readings) == pytest.approx(-carried, abs=0.02), "a 0.32 kg post presses the faces together: negative, in newtons"
        assert "(15 g) counts as load" in documented["fields"][""]
        assert _spread(readings) == pytest.approx(sigma[""], rel=0.35)
    elif name == "force_torque":
        force = np.array([r["force"] for r in readings])
        assert force.mean(axis=0) == pytest.approx([0, 0, -carried], abs=0.03) and len(readings[0]["torque"]) == 3
        assert "(42 g) counts as load" in documented["fields"]["force"]
        assert _spread(force) == pytest.approx(sigma["force"], rel=0.35) and _spread([r["torque"] for r in readings]) == pytest.approx(sigma["torque"], rel=0.35)
    elif name == "scale":
        assert abs(np.mean(readings)) < 0.01 and _spread(readings) == pytest.approx(sigma[""], rel=0.35), "grams, zeroed at the start"
        steps = np.array(readings) / build.sensor.params["resolution_g"]
        assert np.abs(steps - np.round(steps)).max() < 1e-6
    elif name in ("distance", "level"):
        expected = 0.42 - 0.02 - 0.2 - 0.01 - build.sensor.pos[2]  # near face of the wall, from the sensor's window on the mast's +x face
        assert np.mean(readings) == pytest.approx(expected, abs=0.002), "metres to the first surface along +Z"
        assert _spread(readings) == pytest.approx(sigma[""], rel=0.35)
    elif name == "bumper":
        assert set(readings) == {0}
    elif name == "lidar":
        params = build.sensor.params
        assert all(len(r["ranges"]) == params["rays"] and r["angle_step_deg"] == 360.0 / params["rays"] for r in readings)
        frames = {r["t"]: r["ranges"][0] for r in readings}
        assert len(frames) == pytest.approx(len(readings) * CONTROL_DT * params["rate_hz"], abs=2), "a new scan every 100 ms"
        assert np.mean(list(frames.values())) == pytest.approx(0.42 - 0.02 - 0.2, abs=0.006) and _spread(list(frames.values())) == pytest.approx(sigma["ranges"], rel=0.5)
    elif name == "depth_camera":
        params = build.sensor.params
        image = np.array(readings[-1]["depth"])
        assert image.shape == (params["rows"], params["columns"]) == (readings[-1]["rows"], readings[-1]["columns"])
        seen = image[image > 0]
        assert seen.min() >= params["range"][0] and seen.max() <= params["range"][1] and len({r["t"] for r in readings}) > 20
    elif name == "imu":
        accel, gyro = np.array([r["accel"] for r in readings]), np.array([r["gyro"] for r in readings])
        assert accel.mean(axis=0) == pytest.approx([0, 0, 9.81], abs=0.02) and gyro.mean(axis=0) == pytest.approx([0, 0, 0], abs=0.002)
        assert _spread(accel) == pytest.approx(sigma["accel"], rel=0.35) and _spread(gyro) == pytest.approx(sigma["gyro"], rel=0.35)
        assert all(abs(np.linalg.norm(r["up"]) - 1.0) < 1e-3 and 0.0 <= r["tilt_deg"] < 1.5 for r in readings)
    elif name == "finger_tactile":
        assert min(readings) >= 0.0 and float(np.sqrt(np.mean(np.square(readings)))) == pytest.approx(sigma[""], rel=0.35), "nothing presses the pad: noise only, never negative"
    elif name == "camera":
        frames = {r["t"]: r["objects"] for r in readings}
        assert len(frames) > 30 and all(set(objects) == {"dish_base_00", "dish_lid_00"} for objects in frames.values()), "the lid hides nothing of the base's tag; both are named"
        lid = np.array([objects["dish_lid_00"]["pos"] for objects in frames.values()])
        truth = episode.data.xpos[episode.lid_body[0]]
        assert lid.mean(axis=0) == pytest.approx(truth, abs=0.002) and all(set(o["dish_lid_00"]) == {"pos", "up"} for o in frames.values())
        distance = float(np.linalg.norm(truth + [0, 0, episode.scene.spec.dish.lid_height_m] - episode.data.site_xpos[episode.sensor_sites["s"]]))
        assert _spread(lid) == pytest.approx(build.sensor.params["noise_m"] + build.sensor.params["noise_per_m"] * distance, rel=0.4)


def test_a_sensor_costs_its_documented_price_and_reads_nothing_unless_bought():
    documented = {entry["type"]: entry["price"] for entry in json.loads((DOCS / "kit.json").read_text())["parts"]}
    bare = assemble([BASE, {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}}])
    sensors = list(SENSOR_SCENES)
    assert set(sensors) == {name for name in kit.CATALOGUE if name != "printed" and kit.build_part(name, {}).sensor is not None}, "every sensor of the kit has a scene above"
    for name in sensors:
        on = "hand.jaw_l" if name == "finger_tactile" else "base.top"
        parts = [BASE, {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top", "offset": [0.04, 0.04]}}]
        extra = {"id": "s", "type": name, "mount": {"xy": [0.5, 0.3], "yaw": 0}} if name == "scale" else {"id": "s", "type": name, "attach": {"to": on}}
        with_sensor = assemble([*parts, extra])
        assert with_sensor.cost - bare.cost == pytest.approx(documented[name]), name
        assert [p.id for p in with_sensor.sensors] == ["s"]
    probe, result, _ = drive([BASE, {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}}], {}, 0.1)
    assert all(obs["sensors"] == {} and set(obs["joints"]) == {"hand"} for obs in probe.seen), "no sensor in the design: nothing but its own encoders"


# -- the ten likely mistakes -------------------------------------------------------------------------


def _arm(change=None) -> list:
    parts = [dict(part, attach=dict(part["attach"])) if "attach" in part else dict(part) for part in ARM_WITH_HAND["parts"]]
    if change:
        change({part["id"]: part for part in parts})
    return parts


def test_mistake_unknown_part_type():
    found = messages(_arm(lambda p: p["pan"].update(type="joint_medium")))
    assert found[0].startswith('error (kit): [pan] unknown part type "joint_medium". Did you mean "joint_m"? The kit has: base_plate,')
    assert len(found) == 2 and found[1].startswith("note (assembly): [pan] not placed until this is fixed: shoulder, upper, elbow"), "one error, and one note for what hangs from it"


def test_mistake_unknown_port():
    found = messages(_arm(lambda p: p["shoulder"]["attach"].update(to="pan.flange")))
    assert found[0] == 'error (assembly): [shoulder] joint_m "pan" has no port "flange"; its ports are: base, side, horn.'
    found = messages(_arm(lambda p: p["shoulder"]["attach"].update(to="pan.horm")))
    assert found[0].endswith('its ports are: base, side, horn. Did you mean "horn"?') and len(found) == 2


def test_mistake_port_already_used():
    found = messages(_arm(lambda p: p["right"]["attach"].update(to="hand.jaw_l")))
    assert found == ['error (assembly): [right] port "hand.jaw_l" already carries "left" and takes only one part; free ports of "hand": jaw_r; to hang several parts from one face put a plate or a beam there first']


def test_mistake_wrong_with():
    found = messages(_arm(lambda p: p["upper"]["attach"].update({"with": "a"})))
    assert found[0].startswith('error (assembly): [upper] "with": "a" is not a port of arm_link; "with" names the port of this part that goes onto "shoulder.horn", one of: base, end, a+, a-, b+, b-. Did you mean "a')
    assert found[0].endswith(('Did you mean "a+"?', 'Did you mean "a-"?'))


def test_mistake_joint_and_link_sizes_that_do_not_pair():
    design, issues = load_design({"name": "x", "parts": _arm(lambda p: p["elbow"].update(type="joint_l"))})
    assert design is not None, "it still assembles: a warning, not an error"
    found = [str(i) for i in issues]
    assert found == [
        'warning (assembly): [elbow] joint_l `elbow` is 80 mm across but the seat `upper.b-` it bolts to is 50 mm: set "far": 80 on `upper`, or use joint_s (50 mm) in place of `elbow`',
        'warning (assembly): [fore] joint_l `elbow` is 80 mm across but the seat `fore.a-` it bolts to is 50 mm: set "size": 80 on `fore`, or use joint_s (50 mm) in place of `elbow`',
    ]
    fixed = _arm(lambda p: (p["elbow"].update(type="joint_l"), p["upper"].update(far=80), p["fore"].update(size=80, far=50)))
    assert messages(fixed) == [], "doing what the message says clears it"
    column = _arm(lambda p: p["column"].update(size=50))
    assert messages(column) == ['warning (assembly): [pan] joint_m `pan` is 64 mm across but the flange `column.end` it bolts to is 50 mm: set "size": 64 on `column`, or use joint_s (50 mm) in place of `pan`']
    assert messages(_arm(lambda p: p["column"].update(size=100))) == [], "a joint on a wider flange is an adapter plate: no warning"


def test_mistake_part_outside_the_bench():
    design = assemble(_arm(lambda p: p["base"].update(mount={"xy": [1.5, 0.0], "yaw": 0})))
    found = [str(i) for i in Episode(get_task("t1_reach"), design, 0).start_issues()]
    assert found == ['error (geometry): [base] is mounted at (1.5, 0), which is not on the bench top: give "mount": {"xy": [x, y]} with x from 0 to 0.7 and y from -0.7 to 0.7'], "said once, at the root"
    mast = [BASE, {"id": "mast", "type": "beam", "length": 1.0, "attach": {"to": "base.top"}}]
    assert not Episode(get_task("t1_reach"), assemble(mast), 0).start_issues(), "a 1 m mast 0.2 m from the bench edge is inside: the test is on the part's box, not a sphere around it"
    tall = assemble([*mast, {"id": "top", "type": "beam", "length": 0.4, "attach": {"to": "mast.end"}}])
    found = [str(i) for i in Episode(get_task("t1_reach"), tall, 0).start_issues()]
    assert found == ['error (geometry): [top] starts up to 208 mm outside the workspace (x -0.15 to 0.85, y -0.85 to 0.85, z up to 1.2 m): move the root, shorten the machine, or fold it with "init"']
    reach = [BASE, {"id": "post", "type": "beam", "length": 0.1, "attach": {"to": "base.top"}}, {"id": "boom", "type": "beam", "length": 0.9, "attach": {"to": "post.end", "with": "-x"}}]
    found = [str(i) for i in Episode(get_task("t1_reach"), assemble(reach), 0).start_issues()]
    assert len(found) == 1 and found[0].startswith("error (geometry): [boom] starts up to 100 mm outside the workspace"), "0.45 m either way along x from 0.2 m: 0.1 m past the margin at the near edge"
    assert not Episode(get_task("t1_reach"), assemble([*reach[:2], dict(reach[2], attach={"to": "post.end", "with": "-x", "roll": 90})]), 0).start_issues(), "turned along the bench it fits"


def test_mistake_self_overlap_at_start():
    design = assemble(_arm(lambda p: p["shoulder"].update(init=3.0)))
    found = [str(i) for i in Episode(get_task("t1_reach"), design, 0).start_issues()]
    assert any(m.startswith("error (geometry): [") and 'overlaps part "' in m and 'change a "roll", an "offset", a length or an "init"' in m for m in found), found
    assert any("inside the bench at the start pose: raise it" in m for m in found), found


def test_mistake_over_budget(tmp_path, capsys):
    path = tmp_path / "design.json"
    path.write_text(json.dumps(ARM_WITH_HAND))
    assert cli.main(["check", str(path), "--task", "t1_reach"]) == 1
    out = capsys.readouterr().out
    assert "against t1_reach: budget $400, design $1618.50 -> OVER BUDGET" in out
    assert "over budget by $1218.50; the dearest parts are `pan` (joint_m, $460.00), `shoulder` (joint_m, $460.00), `elbow` (joint_s, $240.00): use smaller or fewer of them" in out


def test_mistake_unknown_sensor_name_in_controller():
    design = assemble(ARM_WITH_HAND["parts"])
    source = "def step(obs):\n    gap = obs['joints']['hand']\n    return {'hand': 0.02 if obs['sensors']['eye'] else 0.03}\n"
    result, rung, reasons = run_episode(Submission(design, [], source), get_task("t6_plate"), 0)
    assert rung == 5 and result.ended == "controller_error"
    assert reasons == ['MissingReading: obs["sensors"] has no "eye": the sensors of this design are none. A sensor is read only if it is a part of the design: add one (python -m robot_builder kit lists them with what each reads) and use its part id. (controller.py line 3 in step)']
    source = "def step(obs):\n    return {'hand': obs['joints']['gripper']}\n"
    result, rung, reasons = run_episode(Submission(design, [], source), get_task("t6_plate"), 0)
    assert reasons[0].startswith('MissingReading: obs["joints"] has no "gripper": the joints of this design are "pan", "shoulder", "elbow", "wrist", "hand".')
    source = "def helper(x):\n    return 1 / x\ndef step(obs):\n    return {'hand': helper(0)}\n"
    result, rung, reasons = run_episode(Submission(design, [], source), get_task("t6_plate"), 0)
    assert reasons == ["ZeroDivisionError: division by zero (controller.py line 4 in step, then line 2 in helper)"], "the contestant's own lines, and no path of the harness"


def test_mistake_command_out_of_range_and_unknown_actuator():
    design = assemble(ARM_WITH_HAND["parts"])
    source = "def step(obs):\n    return {'hand': 0.5, 'gripper': 0.02, 'pan': 0.1, 'done': obs['t'] > 0.2}\n"
    result, rung, reasons = run_episode(Submission(design, [], source), get_task("t6_plate"), 0)
    events = {e["event"]: e["detail"] for e in result.events}
    assert events["command_clipped"] == "command 0.5 for `hand` is outside its range 0 to 0.07; it was held at 0.07 (reported once per part)"
    assert events["unknown_command"] == "no actuator named ['gripper']; actuators are ['elbow', 'hand', 'pan', 'shoulder', 'wrist']"
    assert len(result.events) == 2 and result.ended == "controller_done"


# -- determinism and what a result records -------------------------------------------------------------


def _run(tmp_path, label, design, controller, task, seed=1):
    out = tmp_path / label
    assert cli.main(["run", str(design), str(controller), "--task", task, "--seed", str(seed), "--no-pictures", "--no-ledger", "--out", str(out), "--workdir", str(tmp_path)]) == 0
    return json.loads((out / "result.json").read_text())


@pytest.mark.parametrize("which", ["lid lifter on t3_lid", "joint-module arm on t6_plate"])
def test_same_design_controller_task_and_seed_give_the_identical_result(which, tmp_path, capsys):
    if which.startswith("lid"):
        design, controller, task = ROOT / "reference" / "t3_lid" / "design.json", ROOT / "reference" / "t3_lid" / "controller.py", "t3_lid"
    else:
        design, controller, task = tmp_path / "design.json", tmp_path / "controller.py", "t6_plate"
        design.write_text(json.dumps(ARM_WITH_HAND))
        controller.write_text(ARM_CONTROLLER)
    first, second = _run(tmp_path, "a", design, controller, task), _run(tmp_path, "b", design, controller, task)
    capsys.readouterr()
    wall_clock = {"controller_seconds"}  # time the controller took on this machine: the one field that is not simulated
    assert {k: v for k, v in first.items() if k not in wall_clock} == {k: v for k, v in second.items() if k not in wall_clock}
    assert first["trace"] and first["sim_seconds"] > 1.0
    assert (first["kit_version"], first["task"], first["seed"]) == (kit.KIT_VERSION, task, 1)
    assert first["design_cost"] == first["cost"] == round(load_design(json.loads(design.read_text()))[0].cost, 2)
    assert re.fullmatch(r"[0-9a-f]{64}", first["design_sha256"]) and re.fullmatch(r"[0-9a-f]{64}", first["controller_sha256"])
    assert first["versions"]["mujoco"] == mujoco.__version__
    other = _run(tmp_path, "c", design, controller, task, seed=2)
    capsys.readouterr()
    assert other["design_sha256"] == first["design_sha256"] and other["seed"] == 2


def test_hashes_tell_designs_and_controllers_apart(tmp_path, capsys):
    design, controller = tmp_path / "design.json", tmp_path / "controller.py"
    controller.write_text(ARM_CONTROLLER)
    design.write_text(json.dumps(ARM_WITH_HAND))
    first = _run(tmp_path, "a", design, controller, "t6_plate")
    design.write_text(json.dumps(ARM_WITH_HAND, indent=4, sort_keys=True))  # the same design, written differently
    same = _run(tmp_path, "b", design, controller, "t6_plate")
    changed = json.loads(json.dumps(ARM_WITH_HAND))
    changed["parts"][4]["length"] = 0.26
    design.write_text(json.dumps(changed))
    controller.write_text(ARM_CONTROLLER + "\n# edited\n")
    other = _run(tmp_path, "c", design, controller, "t6_plate")
    capsys.readouterr()
    assert same["design_sha256"] == first["design_sha256"] and same["controller_sha256"] == first["controller_sha256"]
    assert other["design_sha256"] != first["design_sha256"] and other["controller_sha256"] != first["controller_sha256"]


# -- the reference machines, through the same door a contestant uses ----------------------------------


@pytest.mark.parametrize("name", ["t1_reach", "t3_lid"])
def test_reference_machine_is_within_budget_and_solves_its_task(name):
    task = get_task(name)
    submission = load_submission(ROOT / "reference" / name / "design.json", ROOT / "reference" / name / "controller.py")
    assert not submission.design_issues and submission.design.cost <= task.budget
    result, rung, reasons = run_episode(submission, task, 0)
    assert rung == 8 and result.score == pytest.approx(1.0), (rung, reasons)
