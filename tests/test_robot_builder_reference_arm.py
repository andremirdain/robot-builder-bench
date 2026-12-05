"""The reference arm built of joint modules (reference/t5_pour_arm): it assembles within the budget of
t5_pour, holds up in the hardware check with a full flask, its controller's own kinematics agree with
the simulator, and one scored episode pours the plate."""

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_builder import verify as V
from robot_builder.design import describe, load_design
from robot_builder.episode import Episode
from robot_builder.evaluate import load_submission, run_episode
from robot_builder.tasks import get_task
from wetlab_arena.spec import AGAR_DENSITY_KG_M3, ML

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reference" / "t5_pour_arm"
TASK = "t5_pour"
CHAIN = ("pan", "shoulder", "elbow", "wrist")
REACHED, MARGIN = 1.0, 0.1  # the score the arm reached on seed 0, and how far below it the test still passes


def raw_design() -> dict:
    return json.loads((FOLDER / "design.json").read_text())


def heaviest_flask_kg() -> float:
    """The flask with the most agar the task can put in it."""
    task = get_task(TASK)
    scene = task.scene(np.random.default_rng(0))
    most_ml = scene.nominal["agar_ml"] * (1.0 + scene.nominal["agar_ml_tolerance"])
    return scene.spec.flask.glass_mass_kg + most_ml * ML * AGAR_DENSITY_KG_M3


def test_the_reference_arm_is_built_of_arm_modules_and_fits_the_budget():
    design, issues = load_design(raw_design())
    assert design is not None and not [i for i in issues if i.severity == "error"]
    task = get_task(TASK)
    assert design.cost <= task.budget
    types = [part.type for part in design.parts.values()]
    assert [t for t in types if t.startswith("joint_")] == ["joint_s", "joint_m", "joint_s", "joint_s"]  # every axis is a joint module
    assert types.count("arm_link") == 2 and types.count("tube") == 1
    assert not [t for t in types if t.startswith("servo") or t in ("beam", "linear_stage", "turntable")]
    assert not Episode(task, design, 0).start_issues()  # it stands on the bench of the task, touching nothing


def test_the_reference_arm_passes_the_hardware_check_with_a_full_flask():
    payload = heaviest_flask_kg()
    assert 0.34 < payload < 0.36
    result = V.verify(raw_design(), payload_kg=payload)
    assert result["load_points"][0]["at"] == "hand"
    statuses = {name: check["status"] for name, check in result["checks"].items()}
    assert "FAIL" not in statuses.values(), statuses
    assert result["verdict"] != "FAIL"


def test_the_controllers_own_kinematics_agree_with_the_simulator():
    spec = importlib.util.spec_from_file_location("reference_arm_controller", FOLDER / "controller.py")
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    design, _ = load_design(raw_design())
    task = get_task(TASK)
    episode = Episode(task, design, 0)
    controller.setup({"dt": 0.02, "task": {"id": task.id, "time_limit_s": task.time_limit_s, **episode.scene.nominal}, "robot": describe(design)})
    arm, model, data = controller.ARM, episode.model, episode.data

    def pose(q):
        for name, value in zip(CHAIN, q):
            data.qpos[model.joint("r:" + name).qposadr[0]] = value
        mujoco.mj_forward(model, data)

    hand = model.body("r:wrist.horn").id  # the palm is bolted to the wrist's output flange
    pose(np.zeros(4))
    neck_in_hand = data.xmat[hand].reshape(3, 3).T @ (arm.neck0 - data.xpos[hand])
    rng = np.random.default_rng(1)
    for q in rng.uniform(-2.5, 2.5, size=(8, 4)):
        pose(q)
        neck = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ neck_in_hand
        assert np.linalg.norm(arm.pose(q)[:3] - neck) < 2e-4  # the design is described to a tenth of a millimetre
    # and the inverse finds the way back to a pose of the family the arm works in
    q = np.array(controller.ELBOW_UP) + np.array([0.4, 0.2, 0.3, -0.5])
    assert arm.pose(arm.solve(arm.pose(q), controller.ELBOW_UP)) == pytest.approx(arm.pose(q), abs=1e-6)


def test_the_reference_arm_pours_the_plate_on_seed_0():
    # about 10 s on a free laptop CPU
    submission = load_submission(str(FOLDER / "design.json"), str(FOLDER / "controller.py"))
    result, rung, reasons = run_episode(submission, get_task(TASK), 0, None)
    assert result.ended == "controller_done" and not reasons
    assert result.score >= REACHED - MARGIN
    assert rung == 8 and result.success
    assert abs(result.metrics["dish_ml"] - 20.0) <= 2.0 and result.metrics["spilled_ml"] <= 1.0
    assert result.components["flask_down"] and not result.components["broken"]
