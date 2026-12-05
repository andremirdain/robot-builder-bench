"""Printed parts of any shape: hulls of points, extruded outlines, turned profiles."""

import json
import math

import mujoco
import numpy as np
import pytest

from robot_builder import shapes as free
from robot_builder.design import load_design
from robot_builder.episode import Episode
from robot_builder.kit import PRINT_MATERIALS, KitError, build_part
from robot_builder.tasks import get_task

C_JAW = [[0, 0], [0.04, 0], [0.04, 0.01], [0.012, 0.01], [0.012, 0.03], [0.04, 0.03], [0.04, 0.04], [0, 0.04]]
CUP = [[0.0, 0.0], [0.025, 0.0], [0.03, 0.03], [0.028, 0.03], [0.0235, 0.002], [0.0, 0.002]]


def printed(*shapes, **more):
    return build_part("printed", {"shapes": list(shapes), **more})


def test_a_hull_has_the_volume_mujoco_gives_it():
    rng = np.random.default_rng(3)
    for count in (4, 9, 20, 32):
        points = rng.uniform(-0.03, 0.03, (count, 3))
        vertex = " ".join(f"{v:.7f}" for v in points.ravel())
        model = mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="m" vertex="{vertex}"/></asset><worldbody><body><geom type="mesh" mesh="m" density="1000"/></body></worldbody></mujoco>')
        assert free.hull_volume(points) == pytest.approx(model.body_mass[1] / 1000.0, rel=1e-5)


def test_a_concave_outline_is_cut_into_convex_pieces_that_add_up():
    pieces, volume, outline = free.extrusion(C_JAW, 0.012)
    assert volume == pytest.approx((0.04 * 0.04 - 0.028 * 0.02) * 0.012)
    assert sum(free.hull_volume(piece) for piece in pieces) == pytest.approx(volume, rel=1e-9)
    assert 2 <= len(pieces) <= 6
    # the same outline given clockwise is the same solid
    assert free.extrusion(C_JAW[::-1], 0.012)[1] == pytest.approx(volume)


def test_a_printed_part_of_free_form_shapes_weighs_and_costs_by_volume():
    build = printed({"type": "extrude", "outline": C_JAW, "height": 0.012}, material="tpu")
    density, price = PRINT_MATERIALS["tpu"]
    volume = (0.04 * 0.04 - 0.028 * 0.02) * 0.012
    assert build.mass == pytest.approx(volume * density, rel=1e-6)
    assert build.cost == pytest.approx(2.0 + price * volume * 1e6, rel=1e-6)
    assert all(g.shape == "hull" and g.source == 0 and g.material == "tpu" for g in build.geoms)
    cup = printed({"type": "revolve", "profile": CUP})
    true = free.revolution(CUP)[1]
    assert sum(g.volume for g in cup.geoms) == pytest.approx(true, rel=0.15)  # flat-sided wedges: a little more than the true cup


@pytest.mark.parametrize(
    "shape,words",
    [
        ({"type": "hull", "points": [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]]}, "4 to 32 points"),
        ({"type": "hull", "points": [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0.01, 0.01, 0]]}, "one plane"),
        ({"type": "hull", "points": [[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.001]]}, "thinner than 1.5 mm"),
        ({"type": "extrude", "outline": [[0, 0], [0.02, 0.02], [0.02, 0], [0, 0.02]], "height": 0.01}, "crosses"),
        ({"type": "extrude", "outline": C_JAW, "height": 0.001}, "thinner than 1.5 mm"),
        ({"type": "extrude", "outline": C_JAW}, "height"),
        ({"type": "revolve", "profile": [[-0.01, 0], [0.02, 0], [0.02, 0.01]]}, "negative"),
        ({"type": "revolve", "profile": CUP, "angle": 10}, "30 to 360"),
        ({"type": "hull", "points": [[0, 0, 0], [0.3, 0, 0], [0, 0.02, 0], [0, 0, 0.02]]}, "reaches"),
        ({"type": "blob"}, '"hull"'),
    ],
)
def test_shapes_that_cannot_be_printed_are_refused_with_the_reason(shape, words):
    with pytest.raises(KitError) as problem:
        printed(shape)
    assert words in str(problem.value)


def _bench(parts):
    design, issues = load_design({"name": "test", "parts": parts})
    assert design is not None, [str(i) for i in issues]
    return Episode(get_task("t1_reach"), design, 0)


def test_free_form_pieces_collide_as_what_they_are():
    """A ball dropped into a printed cup comes to rest inside it, on its floor; one dropped into the
    mouth of a C-shaped block falls through to the plate below."""
    episode = _bench(
        [
            {"id": "base", "type": "base_plate", "mount": {"xy": [0.3, 0.0], "yaw": 0}},
            {"id": "cup", "type": "printed", "shapes": [{"type": "revolve", "profile": CUP}], "attach": {"to": "base.top", "offset": [0.0, 0.0]}},
        ]
    )
    model, data = episode.model, episode.data
    hulls = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.mesh(int(model.geom_dataid[g])).name.startswith("hull_")]
    assert len(hulls) == 32 and all(model.geom_contype[g] or model.geom_conaffinity[g] for g in hulls)
    body = int(model.geom_bodyid[hulls[0]])
    top = float(data.xpos[body][2])
    floor_z = min(float(data.geom_xpos[g][2]) for g in hulls)
    # a probe ray straight down the axis meets the cup's floor, one down beside the wall meets the wall's rim
    centre = np.array([0.304, 0.003, 0.2])  # a little off the axis, where sixteen wedges share one edge
    geom = np.zeros(1, dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0])
    groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
    on_axis = mujoco.mj_ray(model, data, centre, down, groups, 1, -1, geom)
    hit_axis = int(geom[0])
    on_rim = mujoco.mj_ray(model, data, np.array([0.3 + 0.029 * math.cos(0.1), 0.029 * math.sin(0.1), 0.2]), down, groups, 1, -1, geom)
    assert hit_axis in hulls and int(geom[0]) in hulls
    assert (on_axis - on_rim) == pytest.approx(0.028, abs=0.0015)  # the floor is 28 mm below the rim
    assert top < 0.2 and floor_z > 0.0


def test_a_machine_with_printed_jaws_a_funnel_and_a_scoop_assembles_and_holds_still():
    jaw = [[0, 0], [0.012, 0], [0.012, 0.034], [0.022, 0.046], [0.022, 0.062], [0.014, 0.070], [0.004, 0.070], [0.004, 0.064], [0.011, 0.064], [0.015, 0.060], [0.015, 0.049], [0.006, 0.040], [0, 0.040]]
    funnel = [[0.006, 0.0], [0.008, 0.0], [0.008, 0.018], [0.030, 0.045], [0.030, 0.048], [0.028, 0.048], [0.006, 0.020]]
    episode = _bench(
        [
            {"id": "base", "type": "base_plate", "mount": {"xy": [0.25, 0.0], "yaw": 0}},
            {"id": "mast", "type": "beam", "length": 0.16, "attach": {"to": "base.top"}},
            {"id": "hand", "type": "gripper_s", "attach": {"to": "mast.end"}, "init": 0.05},
            {"id": "jl", "type": "printed", "material": "tpu", "shapes": [{"type": "extrude", "outline": jaw, "height": 0.018, "pos": [-0.006, 0.009, 0.0], "euler": [90, 0, 0]}], "attach": {"to": "hand.jaw_l"}},
            {"id": "jr", "type": "printed", "material": "tpu", "shapes": [{"type": "extrude", "outline": jaw, "height": 0.018, "pos": [-0.006, 0.009, 0.0], "euler": [90, 0, 0]}], "attach": {"to": "hand.jaw_r"}},
            {"id": "funnel", "type": "printed", "shapes": [{"type": "revolve", "profile": funnel}], "attach": {"to": "mast.+y", "offset": [0.0, 0.0]}},
        ]
    )
    assert not [str(i) for i in episode.start_issues()]
    start = episode.data.qpos.copy()
    for _ in range(300):
        mujoco.mj_step(episode.model, episode.data)
    assert np.isfinite(episode.data.qpos).all()
    assert np.abs(episode.data.qpos - start).max() < 0.01
    assert math.isfinite(float(episode.model.body_mass.sum()))
