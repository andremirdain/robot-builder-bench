"""The two-arm workcell in MuJoCo: the scripted reference keeps every rule, and each deliberate failure breaks its own.

Needs the robot model (``python -m wetlab_bench fetch``); skipped where it has not been fetched.
"""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from wetlab_bench import robots, scripted  # noqa: E402
from wetlab_bench.workcell import CONTROL_DT, Workcell  # noqa: E402

needs_robot = pytest.mark.skipif(not (robots.menagerie_dir() / "franka_emika_panda" / "panda.xml").is_file(), reason="robot model not fetched: python -m wetlab_bench fetch")


def test_fingertips_reach_what_they_must_hold():
    cell_spec = __import__("wetlab_arena.spec", fromlist=["WetlabSpec"]).WetlabSpec()
    lid = robots.WIDE.contact_q(cell_spec.dish.lid_outer_radius_m)
    neck = robots.VEE.contact_q(cell_spec.flask.neck_outer_diameter_m / 2)
    assert 0.004 < lid < robots.FINGER_MAX_Q, "the lid must fit between the pads with room to open"
    assert 0.004 < neck < robots.FINGER_MAX_Q


@needs_robot
def test_the_arm_is_the_published_franka():
    """Links, joints and limits come from Menagerie untouched; only the fingers are changed."""
    stock = mujoco.MjModel.from_xml_path(str(robots.panda_path()))
    cell = Workcell(seed=0)
    for index in range(1, 8):
        ours, theirs = cell.model.joint(f"pour/joint{index}"), stock.joint(f"joint{index}")
        assert np.allclose(ours.range, theirs.range)
        assert np.allclose(cell.model.actuator(f"pour/actuator{index}").forcerange, stock.actuator(f"actuator{index}").forcerange)
    assert np.isclose(cell.model.body("pour/link7").mass[0], stock.body("link7").mass[0])
    assert set(cell.arms) == {"pour", "lid"}


@needs_robot
def test_observation_and_both_kinds_of_action():
    cell = Workcell(seed=3)
    script = scripted.Scripted(cell, scripted.VARIANTS["pass"])
    cell.place_arms(*script.start_poses())
    obs = cell.observe()
    assert set(obs) == {"t", "arms", "objects", "liquid", "lid_seated"}
    assert obs["arms"]["pour"]["q"].shape == (7,) and obs["lid_seated"]
    assert obs["liquid"]["flask_ml"] == pytest.approx(150.0, rel=0.04) and obs["liquid"]["dish_ml"] == 0.0
    start = obs["arms"]["lid"]["tool_pos"]
    for _ in range(40):  # tool-pose action: lift the lid arm 3 cm
        obs = cell.step({"lid": {"pos": start + [0.0, 0.0, 0.03], "quat": obs["arms"]["lid"]["tool_quat"]}})
    assert obs["arms"]["lid"]["tool_pos"][2] == pytest.approx(start[2] + 0.03, abs=0.002)
    q = obs["arms"]["pour"]["q"].copy()
    q[6] += 0.2
    for _ in range(40):  # joint action
        obs = cell.step({"pour": {"q": q, "grip": 0.02}})
    assert obs["arms"]["pour"]["q"][6] == pytest.approx(q[6], abs=0.01)
    assert obs["t"] == pytest.approx(80 * CONTROL_DT)
    assert not cell.unstable()


@needs_robot
def test_doing_nothing_is_not_a_plate():
    cell = Workcell(seed=0)
    script = scripted.Scripted(cell, scripted.VARIANTS["pass"])
    cell.place_arms(*script.start_poses())
    for _ in range(50):
        cell.step({})
    report = cell.rules.report()
    assert not report["passed"]
    assert report["broken"] == ["fill", "coverage"]  # nothing dirty happened, but there is no agar in the dish


@needs_robot
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_keeps_every_rule(seed):
    report = scripted.run("pass", seed)
    assert report["ended"] == "script_finished"
    assert report["broken"] == [], [(rule["rule"], rule["detail"]) for rule in report["rules"] if not rule["ok"]]
    measured = report["measured"]
    assert 20.0 <= measured["dish_ml"] <= 24.0 and measured["coverage"] >= 0.97 and measured["spilled_ml"] < 0.5
    assert measured["open_s"] <= 5.0 and measured["dish_to_flame_cm_max_while_open"] <= 10.0 and measured["pour_to_flame_cm_max"] <= 10.0


@needs_robot
@pytest.mark.parametrize("name", [name for name in scripted.VARIANTS if name != "pass"])
def test_each_failure_breaks_its_rule(name):
    report = scripted.run(name, 0)
    assert report["ended"] == "script_finished"
    assert not report["passed"]
    missing = set(report["expected_to_break"]) - set(report["broken"])
    assert not missing, f"{name} was meant to break {missing}; broke {report['broken']}"


def test_every_rule_has_a_failure_that_shows_it():
    from wetlab_bench.rules import RULES

    shown = {rule for variant in scripted.VARIANTS.values() for rule in variant.expect}
    assert {rule for rule, _, _ in RULES} - shown <= {"coverage"}, "coverage falls with underfill and miss; every other rule needs its own clip"
