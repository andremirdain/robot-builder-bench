"""One task, one set of rules, two tracks.

A plate poured by the two stock arms of the main track (``wetlab_bench``) and a plate poured by a
robot built from the kit (``robot_builder``, task ``t6_plate``) are graded identically. These tests
fail if that stops being true:

(a) the rule ids, texts and numbers, the monitor, the bench, the seeds and the time limits of the
    builder track are the main track's own objects, not copies;
(b) the same physical outcome gets the same verdict on every rule from both graders: on a stand-in
    bench for all 14 rules, and in the real scenes of both tracks with the labware moved by hand
    (one clean pour, and one outcome for each rule that labware alone can break);
(c) a result file written by the builder track has the layout of the main track's result files,
    which is derived here from the files in ``results/models`` as the main track writes them today;
(d) time is scored by the main track's one function (``wetlab_bench.score.time_score``), on seconds
    that mean the same on both tracks.

The rest covers the one thing the builder track adds: which parts of a kit-built robot are "the
gripper" and what "the arms" are.
"""

from __future__ import annotations

import copy
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from plate_outcomes import OUTCOMES, script  # noqa: E402
from plate_puppet import BYSTANDER, Puppet, play  # noqa: E402
from test_rules import BASE, FLASK, LID, Bench  # noqa: E402  (the stand-in bench of the main track's own tests)

from robot_builder import cli, docs, evaluate, plate, tasks  # noqa: E402
from robot_builder import episode as builder_episode  # noqa: E402
from robot_builder.design import load_design  # noqa: E402
from wetlab_bench import labware as bench_labware  # noqa: E402
from wetlab_bench import policy, robots, rules, score, workcell  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = sorted((ROOT / "results" / "models").glob("*/*.json"))
needs_robot = pytest.mark.skipif(not robots.available("panda"), reason="the main track's robot model is not fetched: python -m wetlab_bench fetch")
PLATE = tasks.get_task("t6_plate")
SEED = 1000  # the first held-out seed of both tracks


def design_of(path_or_dict):
    raw = path_or_dict if isinstance(path_or_dict, dict) else json.loads((ROOT / path_or_dict).read_text())
    design, issues = load_design(raw)
    assert not [issue for issue in issues if issue.severity == "error"], issues
    return design


# -- (a) one source of truth ---------------------------------------------------------------------------


def test_the_rules_and_the_monitor_are_the_main_tracks_own_objects():
    assert plate.RULES is rules.RULES
    assert plate.RuleSpec is rules.RuleSpec and plate.RuleMonitor is rules.RuleMonitor
    assert plate.SPEC == rules.RuleSpec() and asdict(plate.SPEC) == asdict(rules.RuleSpec())
    assert plate.LAYOUT == workcell.CellLayout()
    assert plate.bench_labware is bench_labware
    # the time score and the layout of a result file are the main track's too
    assert plate.time_score is score.time_score and plate.result_record is score.result_record and plate.in_words is score.in_words
    assert plate.ceiling is score.ceiling and plate.STAND_S == score.STANDING_SECONDS  # the standing time that is in every episode's clock
    assert plate.ScoreSpec is score.ScoreSpec and plate.SCORE == score.ScoreSpec()
    assert plate.EPISODE_KEYS is score.EPISODE_KEYS and plate.RESULT_KEYS is score.RESULT_KEYS
    # the measuring code of the builder track's view is the Workcell's, function for function
    for name in ("pos", "axis", "tilt_deg", "speed", "dish_ml", "flask_ml", "spilled_ml", "flow_ml_s", "lid_seated", "flask_lip", "touching", "_scan_contacts"):
        assert inspect.getattr_static(plate.KitCell, name) is inspect.getattr_static(workcell.Workcell, name), name


def test_every_number_of_the_plate_task_is_the_main_tracks():
    assert PLATE.time_limit_s == policy.TIME_LIMIT_S and PLATE.stand_s == policy.STAND_S == score.STANDING_SECONDS
    assert PLATE.held_out == tuple(policy.HELD_OUT_SEEDS) and evaluate.held_out_seeds(None, PLATE) == list(policy.HELD_OUT_SEEDS)
    assert tuple(evaluate.DEV_SEEDS) == tuple(policy.DEV_SEEDS)
    assert PLATE.bench == workcell.CellLayout().bench_size and PLATE.jitter_m == workcell.CellLayout().jitter_m
    assert (builder_episode.CONTROL_DT, builder_episode.TIMESTEP, builder_episode.SETTLE_S) == (workcell.CONTROL_DT, workcell.TIMESTEP, workcell.SETTLE_S)
    spec = rules.RuleSpec()
    assert builder_episode.CRUSH_FORCE_N == spec.crush_force_n and builder_episode.BREAK_FORCE_N == spec.break_force_n
    assert tasks.TARGET_ML == spec.target_ml
    told = PLATE.scene_for(0, np.random.default_rng(0)).nominal  # what a controller is told
    texts = spec.texts()
    assert told["rules"] == [{"id": rule, "judged": when, "text": texts[rule]} for rule, when, _ in rules.RULES]
    assert told["numbers"] == asdict(spec)
    assert told["target_ml"] == spec.target_ml and told["accepted_ml"] == list(spec.fill_window_ml)
    assert told["labware"]["crush_limit_n"] == spec.crush_force_n and told["labware"]["break_limit_n"] == spec.break_force_n
    assert told["flame_xy"] == list(workcell.CellLayout().flame_xy) and told["lamp"]["radius"] == bench_labware.LAMP_RADIUS_M
    assert told["objects_nominal"]["dish_base_00"][:2] == list(workcell.CellLayout().dish_xy) and told["objects_nominal"]["flask"][:2] == list(workcell.CellLayout().flask_xy)


def test_a_number_changed_in_the_one_place_changes_both_tracks():
    changed = rules.RuleSpec(max_open_s=7.0, flame_radius_m=0.12, fill_window_ml=(18.0, 19.0))
    for text in ("no longer than 7 s", "within 12 cm of the flame", "holds 18 to 19 mL"):
        assert any(text in rule["text"] for rule in plate.rule_list(changed)) and text in plate.rules_markdown(changed)
    verdicts = []
    for grade in (main_grader, builder_grader):
        bench = KitBench()
        bench.lid_seated = False
        update, report = grade(bench, changed)
        advance(bench, update, 6.0)  # open for 6 s: too long under the standard rules, allowed under these
        bench.lid_seated = True
        verdicts.append(report()["broken"])
    assert verdicts == [["fill"], ["fill"]]  # 20 mL is outside the changed window; the open time is inside the changed limit


def test_the_brief_states_the_rules_in_the_main_tracks_words(capsys):
    from wetlab_bench.__main__ import main as wetlab_bench_cli

    assert wetlab_bench_cli(["rules", "--markdown"]) == 0
    table = capsys.readouterr().out.strip()
    assert table == plate.rules_markdown()
    brief, ladder = docs.task_markdown(PLATE), docs.tasks_markdown()
    for text in rules.RuleSpec().texts().values():
        assert text in brief and text in ladder
    assert table in brief and table in ladder
    # the time score: the main track's formula, its par and the par's source, read from wetlab_bench.score
    formula = plate.time_score_formula()
    par, most = score.ScoreSpec().par_plates_per_hour, score.ceiling()
    assert formula == ["plates_per_hour = 3600 * accepted_plates / total_bench_seconds", f"time_score      = min(1, plates_per_hour / {par:g})"]
    assert all(line.replace(f"{par:g})", "par_plates_per_hour)") in score.__doc__ for line in formula)  # the main track's own lines
    said = (*formula, f"Par is {par:g} plates per hour: {score.PAR_IN_SHORT}.", f"more than {most['plates_per_hour']:.0f} plates per hour", f"the fixed {score.STANDING_SECONDS:g} s", "`wetlab_bench.score.time_score`")
    for text in (*said, *score.RESULT_KEYS):
        assert text in brief and text in ladder, text
    changed = plate.time_score_markdown(score.ScoreSpec(par_plates_per_hour=300.0))  # one number, one place
    assert "plates_per_hour / 300)" in changed and "Par is 300 plates per hour" in changed and "a time score of" not in changed
    data = docs.task_data(PLATE)
    assert data["info_task"]["rules"] == plate.rule_list() and data["time_limit_s"] == policy.TIME_LIMIT_S


def test_the_generated_docs_in_the_repository_are_current():
    assert (ROOT / "docs" / "t6_plate.md").read_text() == docs.task_markdown(PLATE) + "\n"
    assert (ROOT / "docs" / "tasks.md").read_text() == docs.tasks_markdown() + "\n"


def test_the_readme_shows_the_rules_as_generated():
    assert plate.rules_markdown() in (ROOT / "README.md").read_text()


@needs_robot
def test_both_briefs_state_the_same_rules():
    from wetlab_bench.brief import brief

    main_brief, builder_brief = brief(), docs.task_markdown(PLATE)
    for text in rules.RuleSpec().texts().values():
        assert text in main_brief and text in builder_brief
    # and the same time score: the formula lines, the sentence about par, what no plate earns, the ceiling
    most = score.ceiling()
    for text in (*plate.time_score_formula(), f"Par is {score.ScoreSpec().par_plates_per_hour:g} plates per hour: {score.PAR_IN_SHORT}.", "With no plate accepted the score is 0."):
        assert text in main_brief and text in builder_brief, text
    assert f"more than {most['plates_per_hour']:.0f} plates" in main_brief and f"more than {most['plates_per_hour']:.0f} plates per hour" in builder_brief
    assert f"a time score of {most['time_score']:.2f}" in main_brief and f"a time score of {most['time_score']:.2f}" in builder_brief


# -- (b) the same outcome, the same verdict: on a stand-in bench -------------------------------------


class KitBench(Bench):
    """The main track's stand-in bench, with the one call the builder track's judge makes before it reads contacts."""

    def scan(self):
        pass


def main_grader(bench, spec=None):
    """The main track: ``RuleMonitor`` as ``Workcell`` builds it, reported as ``run_policy`` reports it."""
    monitor = rules.RuleMonitor(spec or rules.RuleSpec(), bench)

    def report():
        out = monitor.report()
        out["rules_kept"] = sum(rule["ok"] for rule in out["rules"])
        return out

    return monitor.update, report


def builder_grader(bench, spec=None):
    """The builder track: the judge its plate task builds, handed the bench in place of an episode."""
    judge = plate.PlateJudge(cell=bench) if spec is None else plate.PlateJudge(cell=bench, spec=spec)
    return judge.update, judge.report


def advance(bench, update, seconds):
    for _ in range(round(seconds / workcell.CONTROL_DT)):
        bench.time += workcell.CONTROL_DT
        update()


def _open_for(seconds):
    def happen(bench, update):
        bench.lid_seated = False
        advance(bench, update, seconds)
        bench.lid_seated = True

    return happen


def _while_open(change):
    def happen(bench, update):
        bench.lid_seated = False
        change(bench)
        advance(bench, update, 0.2)
        bench.lid_seated = True

    return happen


def _during(change, undo=lambda bench: setattr(bench, "contacts", {})):
    def happen(bench, update):
        change(bench)
        advance(bench, update, 0.2)
        undo(bench)

    return happen


def _at_the_end(change):
    def happen(bench, update):
        advance(bench, update, 0.2)
        change(bench)

    return happen


def _pour_far(bench):
    bench.lip, bench.flow_ml_s = np.array([0.26, 0.105, 0.10]), 8.0


def _stop_pouring(bench):
    bench.flow_ml_s = 0.0


# One physical outcome for each rule, as what happens on the bench, and a clean plate.
STAND_IN_OUTCOMES = {
    "clean": ((), _open_for(3.0)),
    "open_time": (("open_time",), _open_for(5.2)),
    "dish_near_flame": (("dish_near_flame",), _while_open(lambda b: b.positions.__setitem__(BASE, np.array([0.26 + 0.11, 0.0, 0.0])))),
    "pour_near_flame": (("pour_near_flame",), _during(_pour_far, _stop_pouring)),
    "lid_never_down": (("lid_never_down",), _while_open(lambda b: setattr(b, "contacts", {(("lid",), ("world",)): (0.2, 0.3)}))),
    "lid_faces_down": (("lid_faces_down",), _while_open(lambda b: b.tilts.__setitem__(LID, 50.0))),
    "no_touch": (("no_touch",), _during(lambda b: setattr(b, "contacts", {(("base",), ("flask",)): (0.5, 0.9)}))),
    "intact (flask knocked)": (("intact",), _during(lambda b: setattr(b, "contacts", {(("flask",), ("world",)): (160.0, 160.0)}))),
    "intact (lid crushed)": (("intact",), _during(lambda b: setattr(b, "contacts", {(("lid",), ("robot", "base", True)): (4.0, 16.0)}))),
    "no_collision (bench)": (("no_collision",), _during(lambda b: setattr(b, "contacts", {(("robot", "base", False), ("world",)): (30.0, 40.0)}))),
    "no_collision (lamp)": (("no_collision",), _during(lambda b: setattr(b, "contacts", {(("lamp",), ("robot", "base", True)): (30.0, 40.0)}))),
    "no_collision (two arms)": (("no_collision",), _during(lambda b: setattr(b, "contacts", {(("robot", "left", False), ("robot", "right", False)): (30.0, 40.0)}))),
    "no_collision (not a gripper)": (("no_collision",), _during(lambda b: setattr(b, "contacts", {(("flask",), ("robot", "base", False)): (30.0, 40.0)}))),
    "fill (under)": (("fill",), _at_the_end(lambda b: setattr(b, "dish_ml", 14.0))),
    "fill (over)": (("fill",), _at_the_end(lambda b: setattr(b, "dish_ml", 26.0))),
    "coverage": (("coverage",), _at_the_end(lambda b: setattr(b.liquid, "coverage", np.array([[0.9]])))),
    "spill": (("spill",), _at_the_end(lambda b: setattr(b, "spilled_ml", 3.5))),
    "pour_temperature (cold)": (("pour_temperature",), _at_the_end(lambda b: setattr(b.liquid, "mean_pour_temperature", np.array([[43.0]])))),
    "pour_temperature (hot)": (("pour_temperature",), _at_the_end(lambda b: setattr(b.liquid, "mean_pour_temperature", np.array([[65.0]])))),
    "closed (lid off)": (("closed",), _at_the_end(lambda b: setattr(b, "lid_seated", False))),
    "closed (still held)": (("closed",), _at_the_end(lambda b: setattr(b, "contacts", {(("lid",), ("robot", "base", True)): (1.0, 2.0)}))),
    "flask_returned (tipped)": (("flask_returned",), _at_the_end(lambda b: b.tilts.__setitem__(FLASK, 20.0))),
    "flask_returned (still held)": (("flask_returned",), _at_the_end(lambda b: setattr(b, "contacts", {(("flask",), ("robot", "base", True)): (20.0, 40.0)}))),
}


def test_the_stand_in_outcomes_cover_every_rule():
    assert {rule for expect, _ in STAND_IN_OUTCOMES.values() for rule in expect} == {rule for rule, _, _ in rules.RULES}


@pytest.mark.parametrize("name", list(STAND_IN_OUTCOMES))
def test_the_same_outcome_gets_the_same_verdict_from_both_graders(name):
    expect, happen = STAND_IN_OUTCOMES[name]
    reports = []
    for grade in (main_grader, builder_grader):
        bench = KitBench()
        update, report = grade(bench)
        happen(bench, update)
        reports.append(report())
    main_report, builder_report = reports
    assert tuple(main_report["broken"]) == expect
    assert builder_report == main_report  # every rule: same verdict, same moment, same words; and the same measured numbers
    assert [(r["rule"], r["ok"]) for r in builder_report["rules"]] == [(r["rule"], r["ok"]) for r in main_report["rules"]]


# -- (b) the same outcome, the same verdict: in the real scenes of both tracks ---------------------


def test_the_hand_moved_outcomes_cover_every_rule_labware_alone_can_break():
    assert {rule for expect, _, _ in OUTCOMES.values() for rule in expect} == {rule for rule, _, _ in rules.RULES} - {"no_collision"}


@needs_robot
@pytest.mark.parametrize("name", list(OUTCOMES))
def test_the_same_hand_moved_plate_is_judged_the_same_in_both_scenes(name):
    expect, changes, before = OUTCOMES[name]
    main, builder = Puppet("main", SEED), Puppet("builder", SEED)
    start, builder_start = main.poses(), builder.poses()
    for body in start:  # the two scenes settle into the same bench before anything is moved
        assert np.allclose(start[body][0], builder_start[body][0], atol=1e-5) and np.allclose(start[body][1], builder_start[body][1], atol=1e-5), body
    main_report = play(main, start, script(start, **changes), before)
    builder_report = play(builder, start, script(start, **changes), before)
    assert tuple(main_report["broken"]) == expect
    assert builder_report["rules"] == main_report["rules"]  # every rule: same verdict, same moment, same words
    assert builder_report == main_report  # and passed, broken, rules_kept and every measured number


@needs_robot
@pytest.mark.parametrize("seed", [0, 4, 1000, 1009])
def test_a_seed_is_the_same_bench_on_both_tracks(seed):
    cell = workcell.Workcell(seed=seed)
    drawn = plate.seed_scene(seed)
    assert drawn["dish_xy"] == cell.dish_xy and drawn["flask_xy"] == cell.flask_xy and drawn["flame_xy"] == cell.flame_xy
    ep = builder_episode.Episode(PLATE, design_of(BYSTANDER), seed)
    assert ep.scene.layout == cell.scene  # the same scene description: bench, dish, flask, lamp
    assert float(ep.liquid.flask_volume[0]) == float(cell.liquid.flask_volume[0])  # the same amount of agar
    assert float(ep.liquid.flask_temp[0]) == float(cell.liquid.flask_temp[0])  # at the same temperature
    assert asdict(ep.scene.spec) == asdict(cell.spec)  # the same dish, flask, agar and protocol numbers
    told_there = policy.describe(cell)["labware"]["flask"]  # and a controller is told the same two start quantities as a policy
    assert PLATE.runtime_info(ep) == {"agar_ml_at_start": told_there["agar_ml_at_start"], "agar_c_at_start": told_there["agar_c_at_start"]}
    # the same labware in the two compiled models, geom for geom, and the same physics options
    a, b = cell.model, ep.model
    for body in (bench_labware.base_name(0), bench_labware.lid_name(0), "flask", "alcohol_lamp", bench_labware.contents_name("flask"), bench_labware.contents_name(bench_labware.base_name(0))):
        ia, ib = a.body(body).id, b.body(body).id
        assert np.allclose(a.body_mass[ia], b.body_mass[ib]) and np.allclose(a.body_inertia[ia], b.body_inertia[ib]) and np.allclose(a.body_pos[ia], b.body_pos[ib]), body
        ga, gb = [g for g in range(a.ngeom) if a.geom_bodyid[g] == ia], [g for g in range(b.ngeom) if b.geom_bodyid[g] == ib]
        assert [a.geom(g).name for g in ga] == [b.geom(g).name for g in gb], body
        for x, y in zip(ga, gb):
            for field in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_contype", "geom_conaffinity", "geom_condim"):
                assert np.allclose(getattr(a, field)[x], getattr(b, field)[y]), (body, a.geom(x).name, field)
    bench_a, bench_b = a.geom("bench").id, b.geom("bench").id
    assert np.allclose(a.geom_size[bench_a], b.geom_size[bench_b]) and np.allclose(a.geom_pos[bench_a], b.geom_pos[bench_b]) and np.allclose(a.geom_friction[bench_a], b.geom_friction[bench_b])
    for option in ("timestep", "integrator", "cone", "impratio", "solver", "iterations", "tolerance", "gravity", "enableflags", "disableflags"):
        assert np.all(getattr(a.opt, option) == getattr(b.opt, option)), option
    cell.close()


# -- (c) the same score card --------------------------------------------------------------------------


def shape(value):
    """The layout of a JSON value: keys of a dict (in order), the layouts a list's items take, the type of anything else."""
    if isinstance(value, dict):
        return {"dict": {key: shape(item) for key, item in value.items()}}
    if isinstance(value, list):
        seen = []
        for item in value:
            if shape(item) not in seen:
                seen.append(shape(item))
        return {"list": seen}
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "null" if value is None else type(value).__name__


def merge(schema, layout):
    """Add one file's layout to the schema: a place that takes several types (``t`` is a number or null) takes all of them."""
    if schema is None:
        return copy.deepcopy(layout)
    if isinstance(schema, dict) and "dict" in schema and isinstance(layout, dict) and "dict" in layout:
        assert list(schema["dict"]) == list(layout["dict"]), "the main track's own result files disagree on their keys"
        return {"dict": {key: merge(schema["dict"][key], layout["dict"][key]) for key in schema["dict"]}}
    if isinstance(schema, dict) and "list" in schema and isinstance(layout, dict) and "list" in layout:
        items = None
        for item in schema["list"] + layout["list"]:
            items = merge(items, item)
        return {"list": [] if items is None else [items]}
    kinds = schema["any"] if isinstance(schema, dict) and "any" in schema else [schema]
    more = layout["any"] if isinstance(layout, dict) and "any" in layout else [layout]
    kinds = kinds + [kind for kind in more if kind not in kinds]
    return kinds[0] if len(kinds) == 1 else {"any": kinds}


def conforms(value, schema, where="result") -> list:
    """Every way ``value`` departs from ``schema``."""
    if isinstance(schema, dict) and "any" in schema:
        return [] if any(not conforms(value, kind, where) for kind in schema["any"]) else [f"{where}: {shape(value)} is none of {schema['any']}"]
    if isinstance(schema, dict) and "dict" in schema:
        if not isinstance(value, dict):
            return [f"{where}: not an object"]
        if list(value) != list(schema["dict"]):
            return [f"{where}: keys {list(value)} are not {list(schema['dict'])}"]
        return [problem for key, item in value.items() for problem in conforms(item, schema["dict"][key], f"{where}.{key}")]
    if isinstance(schema, dict) and "list" in schema:
        if not isinstance(value, list):
            return [f"{where}: not a list"]
        return [problem for index, item in enumerate(value) for problem in (conforms(item, schema["list"][0], f"{where}[{index}]") if schema["list"] else [f"{where}: the main track's lists here are empty"])]
    return [] if shape(value) == schema else [f"{where}: {shape(value)} where the main track has {schema}"]


def as_written_today(stored: dict) -> dict:
    """A stored main-track result file as ``python -m wetlab_bench eval --json`` writes it now: the same episodes, and
    the time score its writer (``wetlab_bench.score.result_record``) gives them. Files stored before time was scored
    lack those top-level numbers and nothing else."""
    return score.result_record(stored["policy"], stored["episodes"])


def main_track_schema():
    """The layout of a main-track result file, from every result file of the model runs in this repository."""
    schema = None
    for path in RESULTS:
        schema = merge(schema, shape(as_written_today(json.loads(path.read_text()))))
    return schema


def test_the_schema_is_read_from_real_main_track_results():
    assert len(RESULTS) >= 40
    schema = main_track_schema()
    assert list(schema["dict"]) == ["policy", "accepted", *score.RESULT_KEYS, "episodes"]
    episode = schema["dict"]["episodes"]["list"][0]["dict"]
    assert tuple(episode) == plate.EPISODE_KEYS == score.EPISODE_KEYS
    assert list(episode["rules"]["list"][0]["dict"]) == ["rule", "judged", "text", "ok", "t", "detail"]
    for path in RESULTS:  # every one of those files is what its episodes are written as today, give or take the time score
        stored = json.loads(path.read_text())
        today = as_written_today(stored)
        assert conforms(today, schema) == [], path.name
        assert today["episodes"] == stored["episodes"] and today["accepted"] == stored["accepted"] and today["policy"] == stored["policy"], path.name
        assert [key for key in today if key not in score.RESULT_KEYS] == [key for key in stored if key not in score.RESULT_KEYS], path.name


DONE_AT_ONCE = "def step(obs):\n    return {'done': True}\n"


def plate_card(tmp_path, command, *more):
    design, controller = tmp_path / "design.json", tmp_path / "controller.py"
    design.write_text(json.dumps(BYSTANDER))
    controller.write_text(DONE_AT_ONCE)
    out = tmp_path / f"{command}.json" if command == "submit" else tmp_path / "run"
    assert cli.main([command, str(design), str(controller), "--task", "t6_plate", "--workdir", str(tmp_path), "--out", str(out), *more]) == 0
    return json.loads((out if command == "submit" else out / "result.json").read_text())


def check_card(card, seeds):
    main_card = as_written_today(json.loads((ROOT / "results" / "models" / "first_try" / "fable_1.json").read_text()))
    assert list(card) == [*main_card, "builder"]  # the main track's keys, then the one key of this track
    main_part = {key: card[key] for key in main_card}
    assert conforms(main_part, main_track_schema()) == []
    assert main_part == score.result_record(card["policy"], card["episodes"])  # the stored time score is the main track's function of the stored episodes
    assert [episode["seed"] for episode in card["episodes"]] == seeds
    theirs = main_card["episodes"][0]
    for episode in card["episodes"]:
        assert [(r["rule"], r["judged"], r["text"]) for r in episode["rules"]] == [(r["rule"], r["judged"], r["text"]) for r in theirs["rules"]]  # same ids, same words
        assert list(episode["measured"]) == list(theirs["measured"])  # same measurements, same names and units
        assert episode["rules_kept"] == sum(r["ok"] for r in episode["rules"]) and episode["broken"] == [r["rule"] for r in episode["rules"] if not r["ok"]]
        assert episode["passed"] == (not episode["broken"]) and episode["ended"] == "policy_finished" and episode["error"] == ""
        assert episode["broken"] == ["fill", "coverage"]  # a robot that does nothing: no agar, and nothing else done wrong
        assert episode["measured"]["sim_seconds"] == pytest.approx(workcell.CONTROL_DT + policy.STAND_S)
    assert card["accepted"] == 0 and card["time_score"] == 0.0 and card["plates_per_hour"] == 0.0  # no plate accepted, however fast
    assert card["bench_seconds"] == pytest.approx(len(seeds) * (workcell.CONTROL_DT + policy.STAND_S)) and card["par_plates_per_hour"] == score.ScoreSpec().par_plates_per_hour
    assert card["standing_seconds"] == score.STANDING_SECONDS == PLATE.stand_s  # the stand each of these episodes was run with
    extras = card["builder"]
    for key in ("kit_version", "task", "task_version", "cost", "budget", "mass_kg", "parts", "rung", "rung_name", "verify"):
        assert key in extras, key
    assert extras["task"] == "t6_plate" and extras["task_version"] == PLATE.version and extras["parts"] == 1 and extras["rung"] == 6
    assert set(extras["verify"]) >= {"verdict", "payload_kg"}


def test_run_writes_a_result_the_main_tracks_schema_accepts(tmp_path, capsys):
    card = plate_card(tmp_path, "run", "--seed", "0", "--no-pictures")
    check_card(card, [0])
    printed = capsys.readouterr().out
    for text in rules.RuleSpec().texts().values():
        assert text in printed  # the checklist, in the main track's words
    assert "seed 0: plate rejected, 12 of 14 rules kept, ended by policy_finished; broke fill, coverage" in printed
    assert score.in_words(score.time_score(card["episodes"])) in printed  # the main track's line for the time score


def test_submit_scores_on_the_main_tracks_held_out_seeds_and_writes_its_schema(tmp_path, capsys):
    card = plate_card(tmp_path, "submit", "--seeds", "2")
    check_card(card, list(policy.HELD_OUT_SEEDS[:2]))
    assert card["builder"]["seeds"] == list(policy.HELD_OUT_SEEDS[:2])
    printed = capsys.readouterr().out
    assert "0 of 2 plates accepted; 12.0 of 14 rules kept on average" in printed
    assert score.in_words(score.time_score(card["episodes"])) in printed


def test_the_score_cards_in_the_repository_are_main_track_result_files():
    """The cards of the reference machines under results/builder: written by ``submit``, read here as a main-track file is."""
    cards = sorted((ROOT / "results" / "builder" / "t6_plate").glob("*.json"))
    assert cards
    schema = main_track_schema()
    for path in cards:
        text = path.read_text()
        card = json.loads(text)
        main_part = {key: value for key, value in card.items() if key != "builder"}
        assert list(card) == [*main_part, "builder"] and conforms(main_part, schema) == [], path.name
        assert main_part == score.result_record(card["policy"], card["episodes"]), path.name  # the stored time score is the function of the stored episodes
        extras = card["builder"]
        assert extras["task"] == "t6_plate" and extras["task_version"] == PLATE.version and extras["seeds"] == list(policy.HELD_OUT_SEEDS), path.name
        assert [episode["seed"] for episode in card["episodes"]] in ([], list(policy.HELD_OUT_SEEDS)), path.name
        texts = rules.RuleSpec().texts()
        for episode in card["episodes"]:
            assert [(r["rule"], r["judged"], r["text"]) for r in episode["rules"]] == [(rule, when, texts[rule]) for rule, when, _ in rules.RULES], path.name
        assert str(ROOT.parent) not in text, path.name  # a result file does not say where the repository lay


def test_a_result_file_does_not_say_where_the_repository_lies():
    here = str(ROOT)
    raised = f'Traceback | File "{here}/robot_builder/sandbox.py", line 93, in <lambda> | File "controller.py", line 11, in setup | KeyError: \'targets\''
    events = [{"t": 0.0, "event": "controller_error", "detail": raised}]
    assert cli._error_of("controller_error", events) == "KeyError: 'targets'" and cli._error_of("controller_done", events) == ""
    kept = cli._portable({"episodes": [{"events": events}], "reasons": [raised], "cost": 1.5})
    assert here not in json.dumps(kept) and 'File "robot_builder/sandbox.py", line 93' in kept["reasons"][0] and kept["cost"] == 1.5


@needs_robot
def test_doing_nothing_is_judged_the_same_on_both_tracks(tmp_path):
    """The one policy both tracks can run unchanged: stop at once. Same seed, same verdict, same numbers."""

    class Idle:
        def act(self, obs):
            return None

    main_report = policy.run_policy(Idle(), seed=0)
    card = plate_card(tmp_path, "run", "--seed", "0", "--no-pictures", "--no-ledger")["episodes"][0]
    assert card["broken"] == main_report["broken"] == ["fill", "coverage"] and card["rules_kept"] == main_report["rules_kept"]
    assert [(r["rule"], r["ok"], r["detail"]) for r in card["rules"]] == [(r["rule"], r["ok"], r["detail"]) for r in main_report["rules"]]
    skip = {"sim_seconds"}  # the builder's controller is asked once before it can say it is done: one control step more
    assert {k: v for k, v in card["measured"].items() if k not in skip} == {k: v for k, v in main_report["measured"].items() if k not in skip}
    assert card["measured"]["sim_seconds"] == pytest.approx(main_report["measured"]["sim_seconds"] + workcell.CONTROL_DT)


# -- (d) time is scored by the main track's function, on seconds that mean the same -------------------


def episode_of(seed: int, passed: bool, seconds: float) -> dict:
    """An episode report as either track's monitor returns it, with the two things the time score reads set by hand."""
    report = rules.RuleMonitor(rules.RuleSpec(), KitBench()).report()
    report["measured"]["sim_seconds"] = seconds
    report["passed"] = passed
    return {**report, "seed": seed, "rules_kept": sum(rule["ok"] for rule in report["rules"]), "ended": "policy_finished", "error": ""}


def test_the_same_episodes_get_the_same_time_score_on_both_tracks():
    reports = [episode_of(1000, True, 14.5), episode_of(1001, False, 68.0), episode_of(1002, True, 3.2), episode_of(1003, False, 0.02)]
    main_file = score.result_record("policy.py", reports)  # what ``python -m wetlab_bench eval --json`` writes
    card = plate.score_card("policy.py", [plate.episode_card(r["seed"], r, "controller_done") for r in reports], {"kit_version": "x"})
    assert {key: value for key, value in card.items() if key != "builder"} == main_file
    assert list(card) == [*main_file, "builder"]
    assert main_file["bench_seconds"] == 85.72 and main_file["plates_per_hour"] == pytest.approx(3600 * 2 / 85.72, abs=0.01)  # rejected plates' time counts
    # one par, in one place: a changed ScoreSpec changes the builder's card as it changes the main track's file
    changed = score.ScoreSpec(par_plates_per_hour=42.0)
    assert plate.score_card("p", reports, {}, changed)["time_score"] == score.result_record("p", reports, changed)["time_score"] == 1.0
    assert plate.score_card("p", reports, {})["time_score"] == score.time_score(reports)["time_score"] < 1.0
    # nothing simulated (a design refused before the episode): no plates, no bench time, score 0
    assert {key: plate.score_card("p", [], {})[key] for key in score.RESULT_KEYS} == {key: score.time_score([])[key] for key in score.RESULT_KEYS}


def test_an_episodes_seconds_are_the_monitors_clock_on_both_tracks():
    """``measured.sim_seconds`` is written by the one monitor from the one clock it is given: bench time since the episode began."""
    for grade in (main_grader, builder_grader):
        bench = KitBench()
        update, report = grade(bench)
        advance(bench, update, 12.34)
        assert report()["measured"]["sim_seconds"] == 12.34
    # and the builder's clock stops where the main track's does: at the time limit, then the stand
    assert PLATE.time_limit_s + PLATE.stand_s == policy.TIME_LIMIT_S + policy.STAND_S
    assert inspect.getattr_static(plate.KitCell, "time").fget.__code__.co_names == ("episode", "time")  # the episode's own clock, nothing added


# -- what the builder track adds: the gripper and the arms of a kit-built robot ------------------------


def kit_cell(design, seed=0):
    ep = builder_episode.Episode(PLATE, design, seed)
    PLATE.begin(ep)
    return ep, ep.task_state["judge"].cell


def test_which_parts_of_the_reference_machines_are_grippers_and_arms():
    ep, cell = kit_cell(design_of("reference/t5_pour/design.json"))
    assert cell.gripping == {"hand", "finger_l", "finger_r"} and not cell.footing
    owners = {ep.geom_owner[g][1]: cell.geom_owner[g] for g in ep.robot_geoms}
    assert owners["finger_l"] == ("robot", "base", True) and owners["hand"] == ("robot", "base", True)
    assert owners["boom"] == owners["wrist"] == owners["travel"] == ("robot", "base", False)
    labware_owners = {cell.geom_owner[g] for g in range(ep.model.ngeom) if g not in ep.robot_geoms}
    assert labware_owners == {("base",), ("lid",), ("flask",), ("lamp",), ("world",)}  # the monitor's words for everything else
    _, cell = kit_cell(design_of("reference/t3_lid/design.json"))
    assert cell.gripping == {"cup"}
    two_arms, cell = kit_cell(design_of("examples/showcase/two_arm_cell.json"))
    arms = {cell.geom_owner[g][1] for g in two_arms.robot_geoms}
    assert arms == {root.id for root in two_arms.design.roots} and len(arms) == 3  # each root with all it carries is one arm
    _, cell = kit_cell(design_of("examples/showcase/printed_end_effectors.json"))
    assert {part_id for part_id, part in cell.episode.design.parts.items() if part.type == "printed"} <= cell.gripping


def test_wheels_stand_on_the_bench_without_hitting_it():
    raw = json.loads((ROOT / "examples" / "showcase" / "rover_with_arm.json").read_text())
    raw["parts"][0]["mount"] = {"xy": [0.45, -0.50], "yaw": 0}  # parked clear of the labware
    ep, cell = kit_cell(design_of(raw))
    assert cell.footing == {"wl", "wr", "cf", "cb"}
    assert ep._physics(250)  # half a second standing on its wheels
    cell._scan_contacts()  # the main track's scan alone sees the rover's weight on the bench ...
    standing = [total for (a, b), (_, total) in cell.contacts.items() if {a[0], b[0]} == {"robot", "world"}]
    assert standing and sum(standing) > rules.RuleSpec().collision_force_n
    cell.scan()  # ... which is not a collision: wheels and casters are what it stands on
    assert not [key for key in cell.contacts if {key[0][0], key[1][0]} == {"robot", "world"}]
    judge = ep.task_state["judge"]
    judge.update()
    assert "no_collision" not in judge.monitor.violations


LID_LIFTER_OVER_THE_DISH = {"mount": {"xy": [plate.LAYOUT.dish_xy[0], -0.185], "yaw": 0}}  # the t3 reference, moved 4 cm to this bench's dish
SEAL_AND_STAY = """
def setup(info):
    global touch
    parts = {part["id"]: part for part in info["robot"]["parts"]}
    lid = info["task"]["labware"]["dish_lid"]
    touch = lid["sits_at_z_above_base_origin"] + lid["height"] - (parts["cup"]["origin"][2] - 0.033)

def step(obs):
    sealed = obs["joints"]["cup"] > 0.5
    return {"lift": obs["joints"]["lift"] if sealed else max(obs["joints"]["lift"] - 0.0006, touch - 0.001), "cup": 1, "done": sealed}
"""


def test_a_vacuum_cup_sealed_to_the_lid_is_a_gripper_still_holding_it():
    raw = json.loads((ROOT / "reference" / "t3_lid" / "design.json").read_text())
    raw["parts"][0].update(LID_LIFTER_OVER_THE_DISH)
    submission = evaluate.Submission(design_of(raw), [], SEAL_AND_STAY)
    result, rung, _ = evaluate.run_episode(submission, PLATE, 0)
    assert any(event["event"] == "sealed" for event in result.events), result.events
    report = result.report
    closed = next(rule for rule in report["rules"] if rule["rule"] == "closed")
    assert not closed["ok"] and closed["detail"] == "a gripper is still holding the dish"
    assert "no_collision" not in report["broken"] and "intact" not in report["broken"]  # a cup on a lid is a gripper on labware
    assert rung == 6 and result.score == 0.0 and not result.success


def test_the_pour_reference_on_the_plate_task_is_rejected_for_what_it_did():
    """The machine built for t5_pour is placed for that task's layout; on this bench it hits the lamp and pours nothing."""
    submission = evaluate.load_submission(ROOT / "reference" / "t5_pour" / "design.json", ROOT / "reference" / "t5_pour" / "controller.py")
    result, rung, _ = evaluate.run_episode(submission, PLATE, 0)
    report = result.report
    assert report["broken"] == ["no_collision", "fill", "coverage"] and report["rules_kept"] == 11
    hit = next(rule for rule in report["rules"] if rule["rule"] == "no_collision")
    assert hit["detail"].startswith("the base arm hit the lamp")
    assert rung == 6 and result.score == 0.0
