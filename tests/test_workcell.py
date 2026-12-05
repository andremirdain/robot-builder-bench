"""The two-arm workcell in MuJoCo: the scripted reference keeps every rule, and each deliberate failure breaks its own.

Needs the robot model (``python -m wetlab_bench fetch``); skipped where it has not been fetched.
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from wetlab_bench import robots, scripted  # noqa: E402
from wetlab_bench.workcell import CONTROL_DT, Workcell  # noqa: E402

needs_robot = pytest.mark.skipif(not robots.available("panda"), reason="robot model not fetched: python -m wetlab_bench fetch")
needs_fr3 = pytest.mark.skipif(not robots.available("fr3"), reason="robot model not fetched: python -m wetlab_bench fetch")


def test_fingertips_reach_what_they_must_hold():
    cell_spec = __import__("wetlab_arena.spec", fromlist=["WetlabSpec"]).WetlabSpec()
    lid = robots.WIDE.contact_q(cell_spec.dish.lid_outer_radius_m)
    neck = robots.VEE.contact_q(cell_spec.flask.neck_outer_diameter_m / 2)
    assert 0.004 < lid < robots.FINGER_MAX_Q, "the lid must fit between the pads with room to open"
    assert 0.004 < neck < robots.FINGER_MAX_Q


def test_the_lid_never_starts_against_the_lamp():
    """Wherever the jitter puts the dish, the seated lid is clear of the lamp glass: the bench sets no trap of its own."""
    import math

    from wetlab_arena.spec import WetlabSpec
    from wetlab_bench import labware
    from wetlab_bench.workcell import CellLayout

    layout = CellLayout()
    closest = math.hypot(layout.dish_xy[0] - layout.flame_xy[0], layout.dish_xy[1] - layout.flame_xy[1]) - math.sqrt(2) * layout.jitter_m
    assert closest - labware.LAMP_RADIUS_M - WetlabSpec().dish.lid_outer_radius_m >= 0.001


@needs_robot
@pytest.mark.parametrize("seed", [3, 1004, 1009])  # the seeds where a 60 mm lamp pushed the lid off centre
def test_the_lid_starts_centred_on_its_base(seed):
    cell = Workcell(seed=seed)
    obs = cell.start()
    offset = obs["objects"]["dish_lid"]["pos"][:2] - obs["objects"]["dish_base"]["pos"][:2]
    assert np.linalg.norm(offset) < 1e-4 and not any("lamp" in pair for pair in cell.pressing())
    cell.close()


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


@needs_fr3
def test_the_second_body_is_the_published_fr3_with_the_franka_hand():
    stock = mujoco.MjModel.from_xml_path(str(robots.model_path("fr3")))
    panda = mujoco.MjModel.from_xml_path(str(robots.panda_path()))
    cell = Workcell(seed=0, robot="fr3")
    for index in range(1, 8):
        ours, theirs = cell.model.joint(f"lid/fr3_joint{index}"), stock.joint(f"fr3_joint{index}")
        assert np.allclose(ours.range, theirs.range)
        assert np.allclose(cell.model.actuator(f"lid/fr3_joint{index}").forcerange, stock.actuator(f"fr3_joint{index}").forcerange)
    # The hand sits on the FR3's flange exactly as it sits on the Panda's.
    ours, theirs = cell.model.body("lid/hand:hand"), panda.body("hand")
    assert np.allclose(ours.pos, theirs.pos) and np.allclose(np.abs(ours.quat), np.abs(theirs.quat), atol=1e-6)
    assert cell.model.body(ours.parentid[0]).name == "lid/fr3_link7"
    assert cell.arms["pour"].speed.tolist() == [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]


@needs_fr3
@pytest.mark.parametrize("name", ["pass", "slow", "low_pour"])
def test_the_same_script_and_rules_work_on_the_fr3(name):
    report = scripted.run(name, 0, robot="fr3")
    assert report["robot"] == "fr3" and report["ended"] == "script_finished"
    assert set(report["expected_to_break"]) <= set(report["broken"])
    assert report["passed"] == (name == "pass")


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
@pytest.mark.parametrize("agar_ml, flask_ml", [(250.0, 500), (100.0, 250)])
def test_reference_follows_the_flask_it_is_given(agar_ml, flask_ml):
    """Another fill, or the smaller flask the bench picks for 100 mL: the waiting tilts move with the tilt at which that flask starts to pour."""
    from wetlab_bench.policy import run_policy

    cell = Workcell(seed=1000, agar_ml=agar_ml)
    assert cell.spec.flask.nominal_ml == flask_ml
    script = scripted.Scripted(cell)
    starts = scripted.spill_tilt(cell.liquid.flask_vessel, agar_ml)
    assert script.READY < script.NEARLY < starts, "the flask must not pour while it waits beside the dish"
    report = run_policy(script, 1000, cell=cell)
    assert report["passed"], report["broken"]


@needs_robot
def test_reference_waits_at_the_tilts_it_was_filmed_with():
    cell = Workcell(seed=0)
    script = scripted.Scripted(cell)
    assert (script.READY, script.NEARLY) == (scripted.Scripted.READY, scripted.Scripted.NEARLY)
    assert math.degrees(scripted.spill_tilt(cell.liquid.flask_vessel, 150.0)) == pytest.approx(88.8, abs=0.1)
    cell.close()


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


# -- the policy interface --------------------------------------------------------------------------


def test_the_brief_is_generated_from_the_rules():
    from wetlab_bench.brief import brief
    from wetlab_bench.rules import RULES, RuleSpec

    text = brief(rules=RuleSpec(max_open_s=7.0), evaluations=25)
    assert all(f"`{rule}`" in text for rule, _, _ in RULES)
    assert "no longer than 7 s" in text and "at most **25 episodes**" in text
    assert "scripted" not in text.lower(), "the brief must not point at the reference"


def test_the_first_try_brief_offers_no_simulator():
    from wetlab_bench.brief import brief

    practice, first = brief(evaluations=25), brief(first_try=True)
    assert "wetlab_bench eval" in practice and "wetlab_bench lint" not in practice
    assert "wetlab_bench lint" in first and "wetlab_bench eval" not in first and "no practice" in first
    cut = lambda text: text.split("## Trying it")[0].split("## First-try track")[0]  # noqa: E731
    assert cut(practice) == cut(first), "both tracks are told the same things about the bench, the robots and the rules"


def test_the_timed_brief_states_the_time_score_and_the_corrected_brief_is_kept(capsys):
    import importlib.util
    from pathlib import Path

    from wetlab_bench.__main__ import main
    from wetlab_bench.brief import CURRENT, VERSIONS, brief
    from wetlab_bench.policy import STAND_S
    from wetlab_bench.score import STANDING_SECONDS, ScoreSpec

    assert CURRENT == "timed" and VERSIONS == {"corrected": 2, "timed": 3}
    assert STAND_S == STANDING_SECONDS, "the harness lets a plate stand for exactly the time the score counts"
    cut = lambda text: text.split("## How it is scored")  # noqa: E731
    flat = lambda text: " ".join(text.split())  # noqa: E731
    for track in ({"first_try": True}, {"evaluations": 25}):
        timed, corrected = brief(**track), brief(version="corrected", **track)
        assert timed == brief(version="timed", **track), "the current version is the timed one"
        assert cut(timed)[0] == cut(corrected)[0], "a new version changes the scoring section and nothing a contestant is told before it"
        new, old = cut(timed)[1], cut(corrected)[1]
        assert "plates_per_hour = 3600 * accepted_plates / total_bench_seconds" in new
        assert "time_score      = min(1, plates_per_hour / 900)" in new
        assert "A rejected plate earns nothing, however fast it was made" in flat(new) and "time spent on a rejected plate is still spent" in flat(new)
        assert "With no plate accepted the score is 0" in new and "Systec Mediafill" in new and "not a measurement" in flat(new)
        assert "The clock includes the fixed 8 s every poured plate must stand before it is judged" in flat(new)
        assert "no controller can make more than 450 plates per hour here, a time score of 0.50" in flat(new)
        assert "The score is the fraction of plates accepted" in flat(old), "the corrected brief still says what its runs were told"
        assert "plates_per_hour" not in old and "time score" not in old and "per hour" not in old
        assert "scripted" not in timed.lower()
    assert "`eval` prints the time score" in brief(evaluations=25) and "eval" not in cut(brief(first_try=True))[1]
    other = brief(score=ScoreSpec(par_plates_per_hour=600.0))
    assert "min(1, plates_per_hour / 600)" in other and "a time score of 0.75" in flat(other), "par is read from ScoreSpec"
    with pytest.raises(ValueError, match="no brief version"):
        brief(version="first")
    assert main(["brief", "--first-try", "--brief-version", "corrected"]) == 0
    assert capsys.readouterr().out == brief(first_try=True, version="corrected") + "\n"
    assert main(["brief", "--first-try"]) == 0
    assert capsys.readouterr().out == brief(first_try=True) + "\n", "the command prints the current version unless told otherwise"
    # the tables have a place for the runs made from each version, under the same number
    spec = importlib.util.spec_from_file_location("summarize_models", Path(__file__).parent.parent / "scripts" / "summarize_models.py")
    tables = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tables)
    named = {(track, wave): name for track, wave, name, _title in tables.SECTIONS}
    for name, wave in VERSIONS.items():
        assert named[("first_try", wave)] == named[("practice", wave)] == name
    assert tables.TIMED_FROM_WAVE == VERSIONS["timed"]


def test_a_contestant_folder_gets_the_version_of_the_brief_asked_for(tmp_path):
    import subprocess

    from wetlab_bench import contest
    from wetlab_bench.brief import brief

    now = contest.set_up("first_try", tmp_path / "now")
    assert (now / "BRIEF.md").read_text() == brief(first_try=True) + "\n" and "time_score" in (now / "BRIEF.md").read_text()
    assert "--brief-version timed" in (now / "wb").read_text()
    before = contest.set_up("practice", tmp_path / "before", episodes=25, brief_version="corrected")
    assert (before / "BRIEF.md").read_text() == brief(evaluations=25, version="corrected") + "\n"
    assert "time_score" not in (before / "BRIEF.md").read_text() and "--brief-version corrected" in (before / "wb").read_text()
    printed = subprocess.run(["./wb", "brief"], cwd=before, capture_output=True, text=True)
    assert printed.stdout == (before / "BRIEF.md").read_text(), "the wrapper prints the brief the folder was given, not the current one"
    with pytest.raises(ValueError, match="brief version"):
        contest.set_up("practice", tmp_path / "never", brief_version="first")


@needs_robot
def test_lint_checks_a_file_without_running_physics(tmp_path, capsys):
    from pathlib import Path

    from wetlab_bench.__main__ import main

    assert main(["lint", "--policy", str(Path(__file__).parent.parent / "examples" / "open_and_close.py")]) == 0
    assert "lint ok" in capsys.readouterr().out
    for body, words in (
        ("def act(obs):\n    return {'pour': {'pos': [0.0], 'quat': [1, 0, 0, 0]}}\n", "pour.pos must be 3"),
        ("import os\n\ndef act(obs):\n    return None\n", "lint failed"),
        ("def act(obs):\n    return obs['nothing']\n", "KeyError"),
    ):
        bad = tmp_path / "bad.py"
        bad.write_text(body)
        assert main(["lint", "--policy", str(bad)]) == 1
        assert words in capsys.readouterr().out


def test_a_policy_file_may_only_import_arithmetic(tmp_path):
    from wetlab_bench.policy import FilePolicy

    good = tmp_path / "good.py"
    good.write_text("import math\nimport numpy as np\n\ndef act(obs):\n    return None\n")
    assert FilePolicy(good).act({}) is None
    for line in ("import wetlab_bench.scripted", "from wetlab_bench import scripted", "import os", "x = open('f')", "import mujoco"):
        bad = tmp_path / "bad.py"
        bad.write_text(f"{line}\n\ndef act(obs):\n    return None\n")
        with pytest.raises(ValueError):
            FilePolicy(bad)
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n")
    with pytest.raises(ValueError, match="no act"):
        FilePolicy(empty)


@needs_robot
def test_example_policy_keeps_the_sterility_rules_but_makes_no_plate():
    from pathlib import Path

    from wetlab_bench.policy import FilePolicy, run_policy

    trace = []
    report = run_policy(FilePolicy(Path(__file__).parent.parent / "examples" / "open_and_close.py"), seed=0, trace=trace)
    assert report["ended"] == "policy_finished" and report["broken"] == ["fill", "coverage"] and report["rules_kept"] == 12
    assert 1.0 < report["measured"]["open_s"] < 5.0
    assert any(not step["lid_seated"] and "dish lid + lid arm" in step["pressing_n"] for step in trace)


@needs_robot
def test_eval_writes_the_time_score_of_its_episodes_into_the_result_file(tmp_path, monkeypatch, capsys):
    """One real episode through ``eval --json``: a stored policy on a held-out seed it was scored on."""
    import json
    from pathlib import Path

    from wetlab_bench.__main__ import main
    from wetlab_bench.score import RESULT_KEYS, STANDING_SECONDS, time_score

    repo = Path(__file__).parent.parent
    monkeypatch.chdir(tmp_path)  # eval keeps its count of development episodes in the working folder
    assert main(["eval", "--policy", str(repo / "submissions" / "practice" / "haiku_3" / "policy.py"), "--seed", "1000", "--json", "new.json"]) == 0
    assert "PLATE ACCEPTED" in (out := capsys.readouterr().out) and "time score" in out
    new = json.loads((tmp_path / "new.json").read_text())
    assert list(new) == ["policy", "accepted", *RESULT_KEYS, "episodes"] and new["accepted"] == 1
    score = time_score(new["episodes"])
    assert {key: new[key] for key in RESULT_KEYS} == {key: score[key] for key in RESULT_KEYS}, "the file's numbers are the function's, from the file's own episodes"
    took = new["episodes"][0]["measured"]["sim_seconds"]
    assert new["bench_seconds"] == took and new["plates_per_hour"] == round(3600 / took, 2) and new["time_score"] == round(3600 / took / 900, 4)
    assert new["standing_seconds"] == STANDING_SECONDS and took > STANDING_SECONDS
    stored = json.loads((repo / "results" / "models" / "practice" / "haiku_3.json").read_text())["episodes"][0]
    assert stored["seed"] == 1000 and took == pytest.approx(stored["measured"]["sim_seconds"], abs=0.5), "the stored episode, made before time was scored, took the same time"


@needs_robot
def test_a_broken_policy_is_reported_not_raised():
    from wetlab_bench.policy import run_policy

    class Raises:
        def act(self, obs):
            raise RuntimeError("boom")

    class WrongShape:
        def act(self, obs):
            return {"pour": {"pos": [0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}}

    class UnknownArm:
        def act(self, obs):
            return {"left": {"grip": 0.0}}

    for policy, words in ((Raises(), "boom"), (WrongShape(), "pour.pos must be 3"), (UnknownArm(), "no arm called 'left'")):
        report = run_policy(policy, seed=0)
        assert report["ended"] == "policy_error" and words in report["error"]
        assert not report["passed"]


@needs_robot
def test_time_limit_ends_an_episode_and_pictures_can_be_asked_for():
    from wetlab_bench.policy import run_policy

    class Idle:
        seen = None

        def act(self, obs):
            Idle.seen = obs
            return {}

    report = run_policy(Idle(), seed=0, time_limit_s=1.0, images=(("wrist_lid", (64, 64)), ("top", (48, 64))))
    assert report["ended"] == "time_limit" and report["measured"]["sim_seconds"] == pytest.approx(1.0 + 8.0, abs=0.05)
    assert Idle.seen["images"]["wrist_lid"].shape == (64, 64, 3) and Idle.seen["images"]["top"].shape == (48, 64, 3)
    assert Idle.seen["images"]["wrist_lid"].std() > 1.0, "the wrist camera should see something"


@needs_robot
def test_a_vision_language_action_model_gets_pictures_and_joints_only():
    from wetlab_bench.policy import run_policy
    from wetlab_bench.vla import INSTRUCTION, VLAPolicy

    seen = []

    def hold_still(images, state, instruction):
        seen.append((images, state, instruction))
        return np.tile(state, (4, 1))  # a chunk of four steps

    policy = VLAPolicy(hold_still, hold=5)
    report = run_policy(policy, seed=0, time_limit_s=1.0)
    assert report["ended"] == "time_limit" and report["broken"] == ["fill", "coverage"]
    images, state, instruction = seen[0]
    assert set(images) == {"front", "wrist_pour", "wrist_lid"} and all(image.shape == (224, 224, 3) and image.dtype == np.uint8 for image in images.values())
    assert state.shape == (16,) and instruction == INSTRUCTION
    assert policy.calls == len(seen) == 3  # 50 steps, 5 per row, 4 rows per call
    report = run_policy(VLAPolicy(lambda images, state, instruction: np.zeros(7)), seed=0, time_limit_s=1.0)
    assert report["ended"] == "policy_error" and "must return (16,)" in report["error"]


@needs_robot
def test_what_the_brief_says_about_the_hands_is_what_the_model_has():
    """Fingertip reach and joint limits in ``info`` are read off the simulator's own model."""
    from wetlab_bench.policy import describe

    cell = Workcell(seed=0)
    obs = cell.start()
    info = describe(cell)
    for name, tips in (("pour", robots.VEE), ("lid", robots.WIDE)):
        arm, told = cell.arms[name], info["arms"][name]
        tool, axis = cell.data.site_xpos[arm.site], cell.data.site_xmat[arm.site].reshape(3, 3)[:, 2]
        furthest = 0.0
        for geom in range(cell.model.ngeom):
            if cell.model.geom_bodyid[geom] in arm.finger_bodies and cell.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX and cell.model.geom_contype[geom]:
                rotation, half = cell.data.geom_xmat[geom].reshape(3, 3), cell.model.geom_size[geom]
                furthest = max(furthest, float((cell.data.geom_xpos[geom] - tool) @ axis + np.abs(rotation.T @ axis) @ half))
        assert told["fingertips_reach_beyond_tool_point_m"] == pytest.approx(furthest, abs=5e-4) == pytest.approx(tips.reach_m, abs=5e-4)
        limits = np.array(told["joint_limits_rad"])
        assert np.all(limits[:, 0] < obs["arms"][name]["q"]) and np.all(obs["arms"][name]["q"] < limits[:, 1])
    assert info["labware"]["dish"]["seated_lid_underside_above_bench_m"] == pytest.approx(obs["objects"]["dish_lid"]["pos"][2], abs=3e-4)
    cell.close()


@needs_robot
def test_a_contestant_folder_offers_only_what_its_track_allows(tmp_path):
    import subprocess

    from wetlab_bench import contest

    first = contest.set_up("first_try", tmp_path / "first")
    assert {path.name for path in first.iterdir()} == {"BRIEF.md", "PROMPT.md", "example_open_and_close.py", "wb"}
    assert str(first) in (first / "PROMPT.md").read_text() and "no practice episodes" in (first / "PROMPT.md").read_text()
    run = lambda folder, *words: subprocess.run(["./wb", *words], cwd=folder, capture_output=True, text=True)  # noqa: E731
    assert "lint ok" in run(first, "lint", "--policy", "example_open_and_close.py").stdout
    refused = run(first, "eval", "--policy", "example_open_and_close.py")
    assert refused.returncode == 2 and "no practice episodes" in refused.stdout
    assert "5 s" in run(first, "rules").stdout or "5 seconds" in run(first, "rules").stdout
    practice = contest.set_up("practice", tmp_path / "practice", episodes=1)
    assert "1 development episodes" in (practice / "PROMPT.md").read_text()
    assert run(practice, "eval", "--policy", "example_open_and_close.py", "--held-out").returncode == 2
    once = run(practice, "eval", "--policy", "example_open_and_close.py", "--seed", "0")
    assert "development episodes used: 1 of 1" in once.stdout, once.stdout + once.stderr
    assert "refused" in run(practice, "eval", "--policy", "example_open_and_close.py", "--seed", "1").stdout
    (first / "policy.py").write_text("def act(obs):\n    return None\n")
    with pytest.raises(FileExistsError):
        contest.set_up("first_try", first)


@needs_robot
def test_a_harness_takes_over_when_the_vla_does_not_reach_its_sub_goal():
    """Code calls the VLA for one sub-goal, checks it, and does the job itself when the time is up."""
    from wetlab_bench.harness import EndEffectorVLA, Harness, Stage, flask_lifted, hold_still
    from wetlab_bench.policy import run_policy

    policy = Harness(EndEffectorVLA(hold_still), [Stage("grasp", "pick up the flask", reached=flask_lifted(), limit_s=1.0)], then=scripted.Scripted())
    report = run_policy(policy, seed=0)
    assert policy.log == [{"stage": "grasp", "goal": "pick up the flask", "reached": False, "seconds": 1.0, "model_calls": 10}]
    assert report["passed"], report["broken"]  # the stand-in broke nothing, so the code's plate still counts


@needs_robot
def test_a_vla_s_end_effector_steps_move_one_arm_and_nothing_else():
    """Rows of (dx, dy, dz, rx, ry, rz, gripper) are steps in the arm's own frame, from pictures and its own state only."""
    from wetlab_bench.harness import EndEffectorVLA, Harness, Stage
    from wetlab_bench.policy import run_policy

    seen = []

    def up(images, state, instruction):
        seen.append((images, state, instruction))
        return np.array([[0, 0, 1.0, 0, 0, 0, -1.0]] * 5)  # a chunk: straight up, fingers open

    cell = Workcell(seed=0)
    policy = Harness(EndEffectorVLA(up), [Stage("lift", "raise the hand", limit_s=1.0)])
    before = cell.start()["arms"]
    report = run_policy(policy, seed=0, cell=cell)
    images, state, instruction = seen[0]
    assert list(images) == ["front", "wrist"] and all(image.shape == (256, 256, 3) for image in images.values())
    assert state.shape == (8,) and instruction == "raise the hand"
    assert len(seen) == 2 and policy.log[0]["reached"] is False  # ten steps a second, five per chunk, for one second
    after = cell.observe()["arms"]
    assert after["pour"]["tool_pos"][2] - before["pour"]["tool_pos"][2] > 0.05, "the pour hand should have risen"
    assert np.linalg.norm(after["lid"]["tool_pos"] - before["lid"]["tool_pos"]) < 0.002, "the other arm was not asked to move"
    assert report["ended"] == "policy_finished"


@needs_robot
def test_the_lab_backdrop_changes_what_cameras_see_and_nothing_else():
    """Same seed, same controller: the plate and every number measured on it are identical; the pictures are not."""
    from wetlab_bench.policy import run_policy

    reports, pictures, sizes = {}, {}, {}
    for backdrop in ("plain", "lab"):
        cell = Workcell(seed=1, backdrop=backdrop)
        sizes[backdrop] = (cell.model.nq, cell.model.nv, cell.model.nu, cell.model.nbody)
        reports[backdrop] = run_policy(scripted.Scripted(), 1, cell=cell)
        pictures[backdrop] = cell.render("front", (96, 128))
    assert sizes["plain"] == sizes["lab"]
    assert reports["plain"]["passed"] and reports["lab"]["passed"]
    assert reports["plain"]["measured"] == reports["lab"]["measured"]
    assert reports["plain"]["broken"] == reports["lab"]["broken"]
    assert np.abs(pictures["plain"].astype(int) - pictures["lab"].astype(int)).mean() > 5
    with pytest.raises(ValueError):
        Workcell(seed=1, backdrop="nowhere")


@needs_robot
def test_demonstrations_play_back_to_an_accepted_plate_and_never_come_from_held_out_seeds():
    from wetlab_bench import demos

    arrays, report = demos.record(2, cameras=(("front", (32, 32)), ("wrist_pour", (32, 32))), hold=5)
    assert report["passed"]
    frames = len(arrays["state"])
    assert arrays["state"].shape == (frames, 16) and arrays["action"].shape == (frames, 16) and frames > 100
    assert arrays["image_front"].shape == (frames, 32, 32, 3) and arrays["image_wrist_pour"].dtype == np.uint8
    assert np.abs(arrays["action"][:-1, :7] - arrays["state"][1:, :7]).max() < 0.2  # a target is near where the arm is next
    again = demos.play_back(arrays["action"], 2, hold=5)  # through the adapter a camera-driven model uses
    assert again["passed"], again["broken"]
    with pytest.raises(ValueError):
        demos.record(1003)

