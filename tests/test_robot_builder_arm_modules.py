"""The industrial arm family: joint modules, round arm links and flanged columns."""

import math

import pytest

from robot_builder import kit
from robot_builder import verify as V
from robot_builder.design import load_design
from robot_builder.episode import Episode
from robot_builder.tasks import get_task

ALUMINIUM = kit.STRUCTURAL["aluminium"]
E, G = ALUMINIUM["youngs"], 9.81
JOINTS = ("joint_s", "joint_m", "joint_l", "joint_xl")
SIZES = sorted(kit.ARM_SIZES)


def six_axis(shoulder="joint_xl", elbow="joint_l") -> dict:
    """A six-axis arm the way an industrial one is built: joint, link, joint, link, three wrist joints."""
    big, mid = int(kit.JOINTS[shoulder][0] * 1000), int(kit.JOINTS[elbow][0] * 1000)
    return {
        "name": "six-axis arm of joint modules",
        "parts": [
            {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
            {"id": "pedestal", "type": "tube", "size": big, "length": 0.06, "attach": {"to": "base.top"}},
            {"id": "pan", "type": shoulder, "attach": {"to": "pedestal.end"}},
            {"id": "shoulder", "type": shoulder, "attach": {"to": "pan.horn", "with": "side"}, "init": -0.5},
            {"id": "upper", "type": "arm_link", "size": big, "far": mid, "length": 0.30, "attach": {"to": "shoulder.horn", "with": "a-"}},
            {"id": "elbow", "type": elbow, "attach": {"to": "upper.b-"}, "init": 1.3},
            {"id": "fore", "type": "arm_link", "size": mid, "far": 64, "length": 0.26, "attach": {"to": "elbow.horn", "with": "a-"}},
            {"id": "wrist1", "type": "joint_m", "attach": {"to": "fore.b-"}, "init": 0.6},
            {"id": "wrist2", "type": "joint_m", "attach": {"to": "wrist1.horn", "with": "side"}},
            {"id": "wrist3", "type": "joint_s", "attach": {"to": "wrist2.horn", "with": "side"}},
            {"id": "hand", "type": "gripper_s", "attach": {"to": "wrist3.horn"}, "init": 0.05},
            {"id": "fl", "type": "finger_vee", "attach": {"to": "hand.jaw_l"}},
            {"id": "fr", "type": "finger_vee", "attach": {"to": "hand.jaw_r"}},
        ],
    }


def test_joint_modules_grow_with_size_and_hold_stiffer_than_servos():
    builds = [kit.build_part(name, {}) for name in JOINTS]
    for small, large in zip(builds, builds[1:]):
        assert large.actuator.force > small.actuator.force and large.mass > small.mass and large.cost > small.cost
    for build in builds:
        assert [p.name for p in build.ports] == ["base", "side", "horn"]
        assert build.port("horn").group == "horn" and build.port("side").group == "case"
        assert build.actuator.command == pytest.approx((-2 * math.pi, 2 * math.pi))  # a full turn each way
    # the drive's position gain is its torque over the error at which it gives all of it
    gain = lambda build: build.actuator.force / build.actuator.stiffness_error  # noqa: E731
    assert gain(kit.build_part("joint_l", {})) > 4 * gain(kit.build_part("servo_xl", {}))  # 36 N m against 30 N m
    assert kit.build_part("joint_l", {}).cost > kit.build_part("servo_xl", {}).cost  # and it is paid for


@pytest.mark.parametrize("size", SIZES)
def test_tube_section_is_a_thin_walled_circle(size):
    spec, section = kit.ARM_SIZES[size], kit.tube_section(size)
    mean, wall = (spec["tube"] - spec["wall"]) / 2, spec["wall"]
    assert section["area"] == pytest.approx(2 * math.pi * mean * wall, rel=1e-9)
    assert section["inertia"] == pytest.approx(math.pi * mean**3 * wall, rel=0.01)  # thin-wall estimate
    assert section["torsion"] == pytest.approx(2 * section["inertia"])
    assert section["kg_per_m"] == pytest.approx(section["area"] * kit.ALUMINIUM_KG_M3)


def test_arm_link_weighs_and_costs_by_length_and_size_and_refuses_what_cannot_be_made():
    short, long = kit.build_part("arm_link", {"length": 0.2, "size": 64}), kit.build_part("arm_link", {"length": 0.4, "size": 64})
    assert long.mass - short.mass == pytest.approx(0.2 * kit.tube_section(64)["kg_per_m"])
    assert long.cost - short.cost == pytest.approx(0.2 * kit.ARM_SIZES[64]["per_m"])
    thick = kit.build_part("arm_link", {"length": 0.4, "size": 100})
    assert thick.mass > long.mass and thick.cost > long.cost
    taper = kit.build_part("arm_link", {"length": 0.4, "size": 100, "far": 64})
    assert long.mass < taper.mass < thick.mass  # the tube of the smaller seat, one large seat
    faces = {p.name: p for p in taper.ports}
    assert faces["b+"].pos[2] == pytest.approx(0.4) and faces["a+"].pos[0] == pytest.approx(-faces["a-"].pos[0])
    assert faces["a+"].pos[0] * 2 == pytest.approx(kit.ARM_SIZES[64]["tube"] + 0.008)
    with pytest.raises(kit.KitError):
        kit.build_part("arm_link", {"length": 0.09, "size": 100})  # two 100 mm seats do not fit in 90 mm


@pytest.mark.parametrize("size", SIZES)
def test_the_hardware_check_bends_an_arm_link_as_a_round_tube(size):
    """A link bolted to a plate by one seat face lies level: a cantilever of its length."""
    length, payload = 0.4, 1.0
    raw = {"name": "link", "parts": [{"id": "base", "type": "base_plate", "mount": {"xy": [0.3, 0.0], "yaw": 0}}, {"id": "arm", "type": "arm_link", "length": length, "size": size, "attach": {"to": "base.top", "with": "a-"}}]}
    design, issues = load_design(raw)
    assert design is not None and not issues, issues
    assert abs(design.parts["arm"].pose[0][2, 2]) < 1e-9  # the tube's axis is level
    section = kit.flex_section("arm_link", {"length": length, "size": size})
    assert section["kg_per_m"] * length == pytest.approx(design.parts["arm"].build.mass)  # all of its weight, spread along it
    w = section["kg_per_m"] * G
    result = V.verify(raw, payload_kg=payload, at="arm.b+", poses=4)
    frame = result["checks"]["frame"]["poses"][0]
    drop = payload * G * length**3 / (3 * E * section["inertia"]) + w * length**4 / (8 * E * section["inertia"])
    assert frame["points"][0]["droop_mm"] == pytest.approx(1000 * drop, rel=1e-4)
    stress = (payload * G * length + w * length**2 / 2) * section["half"] / section["inertia"]
    assert frame["beams"][0]["stress_mpa"] == pytest.approx(stress / 1e6, rel=1e-4)
    assert frame["beams"][0]["kind"] == "tube" and "tube `arm`" in V.report(result)


def test_a_six_axis_arm_of_joint_modules_assembles_holds_still_and_passes_the_hardware_check():
    raw = six_axis()
    design, issues = load_design(raw)
    assert design is not None and not issues, issues
    episode = Episode(get_task("t1_reach"), design, 0)
    assert not [i for i in episode.start_issues() if i.severity == "error"]
    start = dict(episode._observe()["joints"])
    assert episode._physics(500)  # one simulated second holding the start pose: stable with the stiffer drives
    held = episode._observe()["joints"]
    for name in ("shoulder", "elbow", "wrist1"):
        assert abs(held[name] - start[name]) < math.radians(0.5), name
    result = V.verify(raw, payload_kg=0.3)
    assert result["verdict"] == "PASS", V.report(result)
    assert result["checks"]["frame"]["worst_deflection_mm"] < 2.5


def test_a_joint_module_arm_sags_less_than_the_same_arm_on_servos():
    def arm(drive, link):
        return {"name": "arm", "parts": [{"id": "base", "type": "base_plate", "mount": {"xy": [0.3, 0.0], "yaw": 0}}, {"id": "shoulder", "type": drive, "attach": {"to": "base.top", "with": "side"}, "init": math.pi / 2}, link]}  # the arm held level

    servo = arm("servo_xl", {"id": "arm", "type": "beam", "section": 30, "length": 0.35, "attach": {"to": "shoulder.arm"}})
    joint = arm("joint_l", {"id": "arm", "type": "arm_link", "size": 80, "length": 0.35, "attach": {"to": "shoulder.horn", "with": "a-"}})
    droop = {}
    for name, raw, at in (("servo", servo, "arm.end"), ("joint", joint, "arm.b+")):
        design, issues = load_design(raw)
        assert design is not None and not issues, issues
        droop[name] = V.verify(raw, payload_kg=0.5, at=at, poses=1)["checks"]["frame"]["poses"][0]["points"][0]["droop_mm"]
    assert droop["servo"] > 1.0  # millimetres: the arm really is held level, against gravity
    assert droop["joint"] < 0.4 * droop["servo"], droop
