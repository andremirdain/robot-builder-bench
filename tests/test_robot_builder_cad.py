"""The detailed part models change what is seen and nothing that is simulated."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_builder import cad
from robot_builder.design import load_design
from robot_builder.episode import Episode
from robot_builder.evaluate import load_submission, run_episode
from robot_builder.kit import CATALOGUE, build_part
from robot_builder.tasks import get_task

ROOT = Path(__file__).resolve().parents[1]
PRINTED = {"shapes": [{"type": "box", "size": [0.05, 0.03, 0.012], "pos": [0.0, 0.0, 0.006]}, {"type": "cylinder", "radius": 0.008, "length": 0.02, "pos": [0.0, 0.0, 0.022]}]}
FREE_FORM = {
    "shapes": [
        {"type": "extrude", "outline": [[0, 0], [0.04, 0], [0.04, 0.01], [0.012, 0.01], [0.012, 0.03], [0.04, 0.03], [0.04, 0.04], [0, 0.04]], "height": 0.012},
        {"type": "revolve", "profile": [[0.0, 0.0], [0.025, 0.0], [0.03, 0.03], [0.028, 0.03], [0.0235, 0.002], [0.0, 0.002]], "pos": [0.08, 0.0, 0.0]},
        {"type": "hull", "points": [[-0.012, -0.012, 0], [0.012, -0.012, 0], [0.012, 0.012, 0], [-0.012, 0.012, 0], [-0.004, -0.004, 0.03], [0.004, 0.004, 0.03]], "pos": [0.0, 0.07, 0.0]},
    ]
}
VARIANTS = {
    "beam": [{"length": 0.05}, {"length": 0.6}, {"length": 0.25, "section": 30}, {"length": 0.25, "section": 40}, {"length": 0.04, "section": 40}],
    "plate": [{"size": [0.04, 0.2]}],
    "chassis": [{"size": [0.3, 0.2]}],
    "linear_stage": [{"travel": 0.05}, {"travel": 0.6}],
    "finger_flat": [{"length": 0.09, "width": 0.03}],
    "finger_vee": [{"groove": "along"}, {"length": 0.08, "width": 0.03}],
    "camera": [{"tilt": 45.0}],
    "printed": [{**PRINTED, "material": "tpu"}, FREE_FORM, {"shapes": [{**FREE_FORM["shapes"][0], "euler": [90, 0, 0], "pos": [0.0, 0.006, 0.0]}], "material": "tpu"}],
}


def cases():
    for name in CATALOGUE:
        yield name, (PRINTED if name == "printed" else {})
        for params in VARIANTS.get(name, []):
            yield name, params


@pytest.mark.parametrize("name,params", list(cases()), ids=lambda value: value if isinstance(value, str) else json.dumps(value)[:40])
def test_every_part_type_has_a_model_that_stays_inside_what_collides(name, params, monkeypatch):
    monkeypatch.setenv("RBB_CAD_STRICT", "1")
    assert name in cad.MODELS, f"{name} has no detailed model"
    build = build_part(name, params)
    looks = cad.visuals(name, params, build)
    for group in build.groups:
        shapes = [cad.shape(g, 0.0) for g in build.geoms if g.group == group]
        meshes = looks[group]
        if not shapes:
            continue
        assert meshes, f"{name}: nothing is drawn for {group}"
        low = np.min([s.bounds[0] for s in shapes], axis=0)
        high = np.max([s.bounds[1] for s in shapes], axis=0)
        drawn_low = np.min([m.bounds[0] for m in meshes], axis=0)
        drawn_high = np.max([m.bounds[1] for m in meshes], axis=0)
        out = max(float(np.max(low - drawn_low)), float(np.max(drawn_high - high)))
        assert out <= 0.0025, f"{name} {group}: the model sticks {1000 * out:.1f} mm out of what collides"
        # it fills what collides: no model much smaller than its collision shapes
        assert np.all((drawn_high - drawn_low) >= 0.8 * (high - low) - 0.004), f"{name} {group}: the model is much smaller than what collides"
        for m in meshes:
            faces = np.asarray(m.faces)
            vertices = np.asarray(m.vertices, dtype=float)
            assert faces.min() >= 0 and faces.max() < len(vertices) and np.isfinite(vertices).all()


def _built(name: str, monkeypatch, on: bool):
    monkeypatch.setenv("RBB_CAD", "1" if on else "0")
    raw = json.loads((ROOT / "reference" / name / "design.json").read_text())
    design, issues = load_design(raw)
    assert design is not None, issues
    return Episode(get_task(name), design, 0)


@pytest.mark.parametrize("name", ["t1_reach", "t3_lid", "t5_pour"])
def test_models_leave_bodies_joints_masses_and_collisions_alone(name, monkeypatch):
    plain, detailed = _built(name, monkeypatch, False), _built(name, monkeypatch, True)
    a, b = plain.model, detailed.model
    assert (a.nbody, a.njnt, a.nu, a.nq) == (b.nbody, b.njnt, b.nu, b.nq)
    np.testing.assert_allclose(a.body_mass, b.body_mass, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.body_inertia, b.body_inertia, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.body_ipos, b.body_ipos, rtol=0, atol=1e-12)

    def colliders(model):
        keep = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        return sorted((model.geom(g).name, int(model.geom_type[g]), tuple(np.round(model.geom_size[g], 9)), tuple(np.round(model.geom_pos[g], 9)), int(model.geom_bodyid[g])) for g in keep)

    assert colliders(a) == colliders(b)
    meshes = [g for g in range(b.ngeom) if b.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and b.mesh(int(b.geom_dataid[g])).name.startswith("cad_")]
    assert meshes, "no detailed model is drawn"
    for g in meshes:
        assert b.geom_contype[g] == 0 and b.geom_conaffinity[g] == 0 and b.geom_group[g] != 3
    # the same physics from the same start
    for _ in range(200):
        mujoco.mj_step(a, plain.data)
        mujoco.mj_step(b, detailed.data)
    np.testing.assert_allclose(plain.data.qpos, detailed.data.qpos, rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", ["t3_lid", "t5_pour"])
def test_reference_robots_score_the_same_with_and_without_models(name, monkeypatch):
    scores = []
    for on in ("0", "1"):
        monkeypatch.setenv("RBB_CAD", on)
        submission = load_submission(str(ROOT / "reference" / name / "design.json"), str(ROOT / "reference" / name / "controller.py"))
        result, rung, reasons = run_episode(submission, get_task(name), 0, None)
        scores.append((round(float(result.score), 6), result.success, json.dumps(result.metrics, sort_keys=True, default=str)))
    assert scores[0] == scores[1]
    assert scores[1][1] is True


@pytest.mark.parametrize("section", [20, 30, 40])
def test_a_beam_end_that_nothing_is_bolted_to_gets_a_cap_inside_its_envelope(section, monkeypatch):
    monkeypatch.setenv("RBB_CAD_STRICT", "1")
    params = {"length": 0.2, "section": section}
    build = build_part("beam", params)
    side = section / 1000.0
    for free in ((), ("end",), ("base", "end")):
        meshes = cad.visuals("beam", params, build, free)[next(iter(build.groups))]
        points = np.concatenate([np.asarray(m.vertices, dtype=float) for m in meshes])
        low, high = points.min(axis=0), points.max(axis=0)
        assert low[2] >= -0.0025 and high[2] <= 0.2 + 0.0025, f"{section} mm beam with free={free} reaches {low[2]:.4f}..{high[2]:.4f}"
        assert np.all(np.abs(points[:, :2]) <= side / 2 + 0.0025)
    assert cad.asset_name("beam", params, "body", "aluminium", ("end",)) != cad.asset_name("beam", params, "body", "aluminium", ())


def test_beam_sections_cost_and_weigh_more_as_they_get_bigger():
    built = [build_part("beam", {"length": 0.3, "section": s}) for s in (20, 30, 40)]
    assert [round(b.mass, 2) for b in built] == [0.15, 0.27, 0.48]
    assert built[0].cost < built[1].cost < built[2].cost
    with pytest.raises(Exception):
        build_part("beam", {"length": 0.3, "section": 25})
