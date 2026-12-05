"""``python -m robot_builder verify`` against closed-form results: beam theory, statics, and MuJoCo's own numbers."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_builder import cli, kit
from robot_builder import verify as V
from robot_builder.design import load_design

ROOT = Path(__file__).resolve().parents[1]
ALUMINIUM = kit.STRUCTURAL["aluminium"]
E, YIELD = ALUMINIUM["youngs"], ALUMINIUM["yield"]
G = 9.81
SECTIONS = sorted(kit.BEAM_SECTIONS)
BASE = {"id": "base", "type": "base_plate", "mount": {"xy": [0.3, 0.0], "yaw": 0}}


def cantilever(length, side, pieces=1, gravity=(0.0, 0.0, 0.0), tip_mass=0.0, section=None):
    """A horizontal beam along +X, clamped at the origin, cut into ``pieces`` unequal elements."""
    frame = V.Frame(gravity)
    section = section or kit.BEAM_SECTIONS[side]
    cuts = [length * (i / pieces) ** 1.3 for i in range(pieces + 1)]
    nodes = [frame.node((x, 0.0, 0.0), fixed=(i == 0)) for i, x in enumerate(cuts)]
    for i in range(pieces):
        frame.beam(nodes[i], (cuts[i], 0, 0), nodes[i + 1], (cuts[i + 1], 0, 0), (0, 1, 0), section, ALUMINIUM, "beam", side / 2000.0)
    frame.load("tip", nodes[-1], (length, 0, 0), (0.0, 0.0, -1.0))
    if tip_mass:
        frame.mass(nodes[-1], (length, 0, 0), tip_mass)
    return frame, nodes


# -- the frame solver against beam theory -------------------------------------------------------------


@pytest.mark.parametrize("side", SECTIONS)
@pytest.mark.parametrize("pieces", [1, 2, 5])
def test_cantilever_with_a_tip_load_and_its_own_weight(side, pieces):
    length, load = 0.45, 12.0
    section = kit.BEAM_SECTIONS[side]
    inertia, c, w = section["inertia"], side / 2000.0, section["kg_per_m"] * G
    frame, nodes = cantilever(length, side, pieces, gravity=(0, 0, -G))
    solution = frame.solve()
    # tip load alone: P L^3 / (3 E I), root stress P L c / I, base moment P L
    u = solution.combine({"tip": load})
    assert -solution.moved(u, nodes[-1], (length, 0, 0))[2] == pytest.approx(load * length**3 / (3 * E * inertia), rel=1e-9)
    assert max(row[1] for row in solution.beam_stress(u, self_weight=0.0)) == pytest.approx(load * length * c / inertia, rel=1e-9)
    force, moment = solution.reaction(nodes[0], (0, 0, 0), {"tip": load})
    assert force == pytest.approx([0, 0, load], abs=1e-9)
    assert abs(moment[1]) == pytest.approx(load * length, rel=1e-9) and abs(moment[0]) < 1e-9 and abs(moment[2]) < 1e-9
    # its own weight alone: w L^4 / (8 E I), root moment w L^2 / 2; exact at the nodes whatever the mesh
    u = solution.combine({"gravity": 1.0})
    assert -solution.moved(u, nodes[-1], (length, 0, 0))[2] == pytest.approx(w * length**4 / (8 * E * inertia), rel=1e-9)
    assert max(row[1] for row in solution.beam_stress(u)) == pytest.approx(w * length**2 / 2 * c / inertia, rel=1e-9)
    # both together superpose
    u = solution.combine({"gravity": 1.0, "tip": load})
    assert -solution.moved(u, nodes[-1], (length, 0, 0))[2] == pytest.approx(load * length**3 / (3 * E * inertia) + w * length**4 / (8 * E * inertia), rel=1e-9)
    force, moment = solution.reaction(nodes[0], (0, 0, 0), {"gravity": 1.0, "tip": load})
    assert force[2] == pytest.approx(load + w * length, rel=1e-9)
    assert abs(moment[1]) == pytest.approx(load * length + w * length**2 / 2, rel=1e-9)


def test_cantilever_bends_the_same_way_about_either_face_and_twists_and_stretches():
    length, side = 0.3, 20
    section = kit.BEAM_SECTIONS[side]
    frame, nodes = cantilever(length, side, 3)
    frame.load("sideways", nodes[-1], (length, 0, 0), (0, 1.0, 0))
    frame.load("pull", nodes[-1], (length, 0, 0), (1.0, 0, 0))
    frame.load("twist", nodes[-1], (length, 0, 0), (0, 0, 0), (1.0, 0, 0))
    frame.load("arm", nodes[-1], (length, 0.1, 0), (0, 0, -1.0))  # a load on a rigid 0.1 m outrigger
    solution = frame.solve()
    assert solution.moved(solution.combine({"sideways": 1}), nodes[-1], (length, 0, 0))[1] == pytest.approx(length**3 / (3 * E * section["inertia"]), rel=1e-9)
    assert solution.moved(solution.combine({"pull": 1}), nodes[-1], (length, 0, 0))[0] == pytest.approx(length / (E * section["area"]), rel=1e-9)
    twist = length / (ALUMINIUM["shear"] * section["torsion"])
    assert solution.combine({"twist": 1})[6 * nodes[-1] + 3] == pytest.approx(twist, rel=1e-9)
    # the outrigger tip drops by bending plus twist times its arm
    assert -solution.moved(solution.combine({"arm": 1}), nodes[-1], (length, 0.1, 0))[2] == pytest.approx(length**3 / (3 * E * section["inertia"]) + 0.1 * 0.1 * twist, rel=1e-9)


@pytest.mark.parametrize("side", SECTIONS)
def test_l_frame_mast_and_arm(side):
    """A mast of height H clamped at its foot with an arm of length L across its top and a load P
    at the arm's tip: drop = P L^3/(3EI) + (P L) H L/(EI) + P H/(EA); sway = (P L) H^2/(2EI)."""
    height, length, load = 0.5, 0.3, 8.0
    section = kit.BEAM_SECTIONS[side]
    inertia, area = section["inertia"], section["area"]
    frame = V.Frame((0, 0, 0))
    foot, top, tip = frame.node((0, 0, 0), fixed=True), frame.node((0, 0, height)), frame.node((length, 0, height))
    middle = frame.node((0, 0, 0.2))
    frame.beam(foot, (0, 0, 0), middle, (0, 0, 0.2), (1, 0, 0), section, ALUMINIUM, "mast", side / 2000.0)
    frame.beam(middle, (0, 0, 0.2), top, (0, 0, height), (1, 0, 0), section, ALUMINIUM, "mast", side / 2000.0)
    frame.beam(top, (0, 0, height), tip, (length, 0, height), (0, 1, 0), section, ALUMINIUM, "arm", side / 2000.0)
    frame.load("tip", tip, (length, 0, height), (0, 0, -load))
    solution = frame.solve()
    moved = solution.moved(solution.combine({"tip": 1}), tip, (length, 0, height))
    drop = load * length**3 / (3 * E * inertia) + load * length * height * length / (E * inertia) + load * height / (E * area)
    assert -moved[2] == pytest.approx(drop, rel=1e-9)
    assert abs(moved[0]) == pytest.approx(load * length * height**2 / (2 * E * inertia), rel=1e-9)
    # the unit-load split of the drop adds up to the drop: arm bending, mast bending and squash
    split = solution.shares(solution.combine({"tip": 1}), solution.combine({"tip": 1 / load}))
    assert split[("beam", "arm")] == pytest.approx(load * length**3 / (3 * E * inertia), rel=1e-9)
    assert split[("beam", "mast")] == pytest.approx(drop - load * length**3 / (3 * E * inertia), rel=1e-9)
    stress = {name: value for name, value, *_ in solution.beam_stress(solution.combine({"tip": 1}), 0.0)}
    assert stress["mast"] == pytest.approx(load * length * (side / 2000.0) / inertia + load / area, rel=1e-9)


def test_first_natural_frequency_of_a_cantilever():
    length, side = 0.6, 20
    section = kit.BEAM_SECTIONS[side]
    stiffness = 3 * E * section["inertia"] / length**3
    beam_kg = section["kg_per_m"] * length
    # the beam alone: (1.875104^2 / 2 pi) sqrt(E I / (m' L^4))
    frame, _ = cantilever(length, side, 8)
    hertz, _ = frame.solve().frequency()
    assert hertz == pytest.approx(1.875104**2 / (2 * math.pi) * math.sqrt(E * section["inertia"] / (section["kg_per_m"] * length**4)), rel=1e-4)
    # a heavy tip mass on it: (1 / 2 pi) sqrt(3 E I / ((m + 0.2357 m_beam) L^3)), Rayleigh's estimate
    frame, nodes = cantilever(length, side, 8, tip_mass=3.0)
    hertz, shape = frame.solve().frequency()
    assert hertz == pytest.approx(math.sqrt(stiffness / (3.0 + 0.2357 * beam_kg)) / (2 * math.pi), rel=2e-3)
    sway = np.linalg.norm(np.asarray(shape).reshape(-1, 6)[:, :3], axis=1)  # a square section bends alike both ways: judge the size of the sway
    assert sway[nodes[-1]] == pytest.approx(sway.max())  # the tip swings most
    # a beam of almost no mass with a tip mass: (1 / 2 pi) sqrt(3 E I / (m L^3))
    light = dict(section, kg_per_m=1e-6)
    frame, nodes = cantilever(length, side, 3, tip_mass=0.4, section=light)
    solution = frame.solve()
    assert solution.frequency()[0] == pytest.approx(math.sqrt(stiffness / 0.4) / (2 * math.pi), rel=1e-5)
    # a mass added for one call only (the payload) does the same
    frame, nodes = cantilever(length, side, 3, section=light)
    assert frame.solve().frequency([(nodes[-1], (length, 0, 0), 0.4)])[0] == pytest.approx(math.sqrt(stiffness / 0.4) / (2 * math.pi), rel=1e-5)


# -- whole designs --------------------------------------------------------------------------------------


def lying_beam(length, side, extra=()):
    """A beam lying flat, bolted to a base plate by the side of one end: a cantilever of its full length."""
    return {"name": "cantilever", "parts": [BASE, {"id": "arm", "type": "beam", "length": length, "section": side, "attach": {"to": "base.top", "with": "-x", "with_offset": [-length / 2, 0]}}, *extra]}


@pytest.mark.parametrize("side", SECTIONS)
def test_a_design_that_is_a_cantilever(side):
    length, payload = 0.5, 1.5
    section = kit.BEAM_SECTIONS[side]
    inertia, c, w = section["inertia"], side / 2000.0, section["kg_per_m"] * G
    design, _ = load_design(lying_beam(length, side))
    assert abs(design.parts["arm"].pose[0][2, 2]) < 1e-9  # the beam's axis is level
    result = V.verify(lying_beam(length, side), payload_kg=payload, at="arm.end", poses=4)
    frame = result["checks"]["frame"]["poses"][0]
    point, beam, reaction = frame["points"][0], frame["beams"][0], frame["reactions"][0]
    load = payload * G
    drop = load * length**3 / (3 * E * inertia) + w * length**4 / (8 * E * inertia)
    assert point["droop_mm"] == pytest.approx(1000 * drop, rel=1e-4)
    assert point["droop_structure_mm"] == pytest.approx(1000 * drop, rel=1e-4)  # no joints: the same
    assert point["droop_per_newton_mm"] == pytest.approx(1000 * length**3 / (3 * E * inertia), rel=1e-4)
    assert point["stiffness_n_per_mm"] == pytest.approx(3 * E * inertia / length**3 / 1000, rel=1e-4)
    stress = (load * length + w * length**2 / 2) * c / inertia
    assert beam["stress_mpa"] == pytest.approx(stress / 1e6, rel=1e-4)
    assert beam["safety_factor"] == pytest.approx(YIELD / stress, rel=1e-4)
    assert reaction["overturning_nm"] == pytest.approx(load * length + w * length**2 / 2, rel=1e-4)
    assert reaction["force_n"][2] == pytest.approx((0.90 + section["kg_per_m"] * length + payload) * G, rel=1e-4)
    # the same overturning moment from the centre of mass (MuJoCo's), not from the frame
    assert result["checks"]["tip"]["rows"][0]["overturning_start_nm"] == pytest.approx(load * length + w * length**2 / 2, rel=1e-4)
    # the beam with the payload on its tip: Rayleigh's estimate for the first frequency
    hertz = math.sqrt(3 * E * inertia / length**3 / (payload + 0.2357 * section["kg_per_m"] * length)) / (2 * math.pi)
    assert result["checks"]["frequency"]["hz"] == pytest.approx(hertz, rel=0.01)


def test_an_attachment_along_the_beam_does_not_change_the_answer():
    length, side = 0.5, 20
    inertia = kit.BEAM_SECTIONS[side]["inertia"]
    sensors = [{"id": f"s{i}", "type": "distance", "attach": {"to": "arm.+x", "offset": [offset, 0]}} for i, offset in enumerate((-0.11, 0.03, 0.2))]
    plain = V.verify(lying_beam(length, side), payload_kg=1.0, at="arm.end", poses=0)["checks"]["frame"]["poses"][0]
    cut = V.verify(lying_beam(length, side, sensors), payload_kg=1.0, at="arm.end", poses=0)["checks"]["frame"]["poses"][0]
    robot = V.Robot(lying_beam(length, side, sensors))
    robot.set_stations([])
    assert len(robot.stations["arm"]) == 5  # two ends and three attachments
    for result in (plain, cut):
        assert result["points"][0]["droop_per_newton_mm"] == pytest.approx(1000 * length**3 / (3 * E * inertia), rel=1e-4)
    # three sensors of 5 g each hang on the cut beam: their weight adds what beam theory says it adds
    extra = sum(0.005 * G * a**2 * (3 * length - a) / (6 * E * inertia) for a in (0.25 - 0.11, 0.25 + 0.03, 0.25 + 0.2))
    assert cut["points"][0]["droop_mm"] - plain["points"][0]["droop_mm"] == pytest.approx(1000 * extra, rel=2e-3)


def servo_arm(length=0.3, servo="servo_m", side=20):
    """A mast, a servo on its side at the top (axis level) and a beam on the servo's arm bracket."""
    return {
        "name": "one joint",
        "parts": [
            BASE,
            {"id": "mast", "type": "beam", "length": 0.2, "section": 40, "attach": {"to": "base.top"}},
            {"id": "shoulder", "type": servo, "attach": {"to": "mast.end", "with": "side", "roll": 90}, "init": math.pi / 2},
            {"id": "arm", "type": "beam", "length": length, "section": side, "attach": {"to": "shoulder.arm"}},
        ],
    }


def test_holding_torque_of_a_servo_with_a_level_arm():
    length, payload = 0.3, 0.7
    robot = V.Robot(servo_arm(length))
    arm, servo = robot.design.parts["arm"], robot.design.parts["shoulder"]
    assert abs((robot.turn(("arm", "body")) @ arm.pose[0])[2, 2]) < 1e-6 and abs(servo.pose[0][2, 2]) < 1e-9  # at the start pose the arm is level; so is the servo's axis
    build = servo.build
    reach = build.port("arm").pos[0]  # from the axis to the face the beam is bolted to
    horn = [g for g in build.geoms if g.group == "horn"]
    horn_moment = build.groups["horn"] * sum(g.volume * g.pos[0] for g in horn) / sum(g.volume for g in horn)
    beam_kg = kit.BEAM_SECTIONS[20]["kg_per_m"] * length
    expected = G * (horn_moment + beam_kg * (reach + length / 2) + payload * (reach + length))
    result = V.verify(servo_arm(length), payload_kg=payload, at="arm.end", poses=32)
    row = result["checks"]["joints"]["rows"][0]
    assert row["joint"] == "shoulder" and row["limit"] == 4.0
    assert row["start"] == pytest.approx(expected, rel=1e-4)
    assert row["worst"] == pytest.approx(expected, rel=1e-4)  # level is the hardest pose there is
    assert row["use"] == pytest.approx(row["worst"] / 4.0, rel=1e-4)
    assert row["status"] == "WARN" and result["checks"]["joints"]["status"] == "WARN"  # about 65 % of 4 N m
    assert any("servo_l" in fix for fix in result["checks"]["joints"]["fixes"])
    # without the payload: m g L / 2 of the beam (plus the bracket)
    row = V.verify(servo_arm(length), at="arm.end", poses=0)["checks"]["joints"]["rows"][0]
    assert row["start"] == pytest.approx(G * (horn_moment + beam_kg * (reach + length / 2)), rel=1e-4)
    # a servo too small for it fails, and the report says what to use
    result = V.verify(servo_arm(length, "servo_s"), payload_kg=payload, at="arm.end", poses=0)
    assert result["checks"]["joints"]["status"] == "FAIL" and result["verdict"] == "FAIL"
    assert "fix: servo_s at `shoulder` holds" in V.report(result)


def test_the_give_of_the_joints_is_what_mujoco_says_it_is(monkeypatch):
    """With bearings made rigid and no beam in the chain, the frame's deflection must equal the sag
    of the position-controlled joints: -J (holding load / position gain), from MuJoCo's own Jacobian."""
    for key in list(V.ASSUMED_BEARINGS):
        monkeypatch.setitem(V.ASSUMED_BEARINGS, key, (1e12, 1e10))
    design = {
        "name": "no beams",
        "parts": [
            BASE,
            {"id": "turn", "type": "turntable", "attach": {"to": "base.top"}, "init": 0.4},
            {"id": "lift", "type": "linear_stage", "travel": 0.3, "attach": {"to": "turn.top", "with": "end_a"}, "init": 0.2},
            {"id": "tilt", "type": "servo_l", "attach": {"to": "lift.carriage", "with": "side"}, "init": 0.3},
            {"id": "reach", "type": "linear_stage", "travel": 0.2, "attach": {"to": "tilt.arm", "with": "end_a"}, "init": 0.15},
            {"id": "wrist", "type": "servo_m", "attach": {"to": "reach.carriage", "with": "side", "roll": 30}, "init": -0.5},
            {"id": "hand", "type": "gripper_w", "attach": {"to": "wrist.arm"}, "init": 0.08},
            {"id": "fl", "type": "finger_flat", "length": 0.07, "attach": {"to": "hand.jaw_l"}},
            {"id": "fr", "type": "finger_flat", "length": 0.07, "attach": {"to": "hand.jaw_r"}},
        ],
    }
    payload = 0.3
    robot = V.Robot(design)
    points, _ = V.load_points(robot, None)
    robot.set_stations(points)
    frame, node, locked = V.build_frame(robot, points, lock_joints=False)
    assert not locked
    solution = frame.solve()
    point = points[0]
    key = (point["part"], point["group"])
    spot = robot.carry(key, point["zero"])
    moved = solution.moved(solution.combine({"gravity": 1.0, "p0": payload * G}), node(key), spot)
    model, data = robot.model, robot.data
    jac = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, spot, robot.group_body[key])
    hold = data.qfrc_bias - jac.T @ np.array([0, 0, -payload * G])
    sag = np.zeros(model.nv)
    for joint in robot.joints:
        sag[joint["dof"]] = -hold[joint["dof"]] / joint["gain"]
    assert np.linalg.norm(moved) > 5e-4  # there is something to compare
    assert moved == pytest.approx(jac @ sag, rel=1e-5, abs=1e-9)
    # and the first frequency of one sprung joint is sqrt(gain / inertia about it), armature included
    single = {"name": "one servo", "parts": [BASE, {"id": "pan", "type": "servo_l", "attach": {"to": "base.top"}}, {"id": "slab", "type": "plate", "size": [0.3, 0.1], "attach": {"to": "pan.arm"}}]}
    robot = V.Robot(single)
    robot.set_stations([])
    hertz, _ = V.build_frame(robot, [], lock_joints=False)[0].solve().frequency()
    inertia = np.zeros(robot.model.nv)
    mujoco.mj_mulM(robot.model, robot.data, inertia, np.ones(robot.model.nv))  # one joint: M itself, armature included
    assert hertz == pytest.approx(math.sqrt(robot.joints[0]["gain"] / inertia[0]) / (2 * math.pi), rel=1e-5)


def test_drive_give_is_the_sag_of_a_settled_simulation():
    """The share of the drop put down to the drives is what the simulator shows when the same
    compiled model is left to settle with its commands at the start pose. The simulator's beams and
    bearings are rigid; its joints have a little friction, hence the tolerance."""
    design = servo_arm(0.4, "servo_m", 40)
    point = V.verify(design, at="arm.end", poses=0)["checks"]["frame"]["poses"][0]["points"][0]
    assert 3.0 < point["droop_drives_mm"] < point["droop_mm"]
    robot = V.Robot(design)
    model, data = robot.model, robot.data
    tip = ("arm", "body")
    end = robot.design.parts["arm"].port_world(robot.design.parts["arm"].build.port("end"))[1]
    before = robot.carry(tip, end).copy()
    data.ctrl[0] = robot.q_start[robot.joints[0]["qadr"]]
    for _ in range(2000):
        mujoco.mj_step(model, data)
    assert 1000 * (before - robot.carry(tip, end))[2] == pytest.approx(point["droop_drives_mm"], rel=0.02)


def test_masses_centres_and_inertias_are_those_of_the_compiled_model():
    cup = [[0.0, 0.0], [0.025, 0.0], [0.03, 0.03], [0.028, 0.03], [0.0235, 0.002], [0.0, 0.002]]
    wedge = [[-0.012, -0.012, 0], [0.012, -0.012, 0], [0.012, 0.012, 0], [-0.012, 0.012, 0], [-0.004, -0.004, 0.03], [0.004, -0.004, 0.03], [0.004, 0.004, 0.03], [-0.004, 0.004, 0.03]]
    design = servo_arm(0.2)
    design["parts"] += [
        {"id": "hand", "type": "gripper_s", "attach": {"to": "arm.end"}, "init": 0.04},
        {"id": "cup", "type": "printed", "shapes": [{"type": "revolve", "profile": cup}, {"type": "hull", "points": wedge, "pos": [0.03, 0, 0.01], "euler": [20, 30, 40]}, {"type": "sphere", "radius": 0.006, "pos": [0, 0.02, 0.04]}], "attach": {"to": "arm.+y", "offset": [0.02, 0]}},
        {"id": "eye", "type": "camera", "tilt": 30, "attach": {"to": "arm.-y"}},
    ]
    robot = V.Robot(design)
    robot.pose(robot.q_start)
    model, data = robot.model, robot.data
    for body in range(1, model.nbody):
        keys = [key for key, b in robot.group_body.items() if b == body]
        lumps = [robot.lump(key) for key in keys]
        mass = sum(m for m, _, _ in lumps)
        centre = sum(m * c for m, c, _ in lumps) / mass
        inertia = sum(i + m * (float((c - centre) @ (c - centre)) * np.eye(3) - np.outer(c - centre, c - centre)) for m, c, i in lumps)
        assert mass == pytest.approx(model.body_mass[body], rel=1e-5)
        assert centre == pytest.approx(data.xipos[body], abs=2e-6)
        assert np.linalg.eigvalsh(inertia) == pytest.approx(np.sort(model.body_inertia[body]), rel=1e-4)
    # and every geom is where the design says it is at the reference configuration
    robot.pose(robot.q_zero)
    for part in robot.design.parts.values():
        for index, geom in enumerate(part.build.geoms):
            if geom.shape != "hull":
                assert data.geom_xpos[model.geom(f"r:{part.id}/{index}").id] == pytest.approx(part.pose[0] @ np.asarray(geom.pos) + part.pose[1], abs=1e-6)


# -- tip-over -------------------------------------------------------------------------------------------


def cart(reach, weight="servo_xl"):
    """A deck on four ball casters at (+-0.06, +-0.04) with a servo out on a level beam."""
    parts = [{"id": "deck", "type": "chassis", "size": [0.16, 0.12], "mount": {"xy": [0.3, 0.0], "yaw": 0}}]
    parts += [{"id": f"c{i}", "type": "caster", "attach": {"to": "deck.under", "offset": [x, y]}} for i, (x, y) in enumerate(((0.06, 0.04), (0.06, -0.04), (-0.06, 0.04), (-0.06, -0.04)))]
    if reach:
        parts += [
            {"id": "boom", "type": "beam", "length": reach, "attach": {"to": "deck.top", "with": "-x", "with_offset": [-reach / 2, 0]}},
            {"id": "weight", "type": weight, "attach": {"to": "boom.end"}},
        ]
    return {"name": "cart", "parts": parts}


def test_tip_over_of_a_free_root():
    centred = V.verify(cart(0.0), poses=0)["checks"]["tip"]
    assert centred["status"] == "PASS"
    assert centred["rows"][0]["contacts"] == 4
    assert centred["rows"][0]["margin_start_mm"] == pytest.approx(40.0, abs=1e-3)  # the casters are 40 mm either side
    # a 0.85 kg servo 0.5 m out: centre of mass by hand, against the caster line at x = 0.06
    reach = 0.5
    deck, caster, beam, servo = 0.16 * 0.12 * 0.006 * kit.ALUMINIUM_KG_M3, 0.03, 0.5 * reach, 0.85
    design, _ = load_design(cart(reach))
    servo_x = float(design.parts["weight"].pose[1][0] + design.parts["weight"].pose[0][0] @ np.array([0.0, 0.0, 0.04])) - 0.3  # mid-height of its case, near enough
    centre = (beam * reach / 2 + servo * servo_x) / (deck + 4 * caster + beam + servo)
    leaning = V.verify(cart(reach), poses=0)
    row = leaning["checks"]["tip"]["rows"][0]
    assert leaning["checks"]["tip"]["status"] == "FAIL" and leaning["verdict"] == "FAIL"
    assert row["margin_start_mm"] == pytest.approx(1000 * (0.06 - centre), abs=2.0)
    assert row["margin_start_mm"] < 0
    assert "fix:" in V.report(leaning) and "outside its support" in V.report(leaning)
    # a payload at the far end makes it worse, by statics
    loaded = V.verify(cart(0.2), payload_kg=0.5, at="weight", poses=0)["checks"]["tip"]["rows"][0]
    bare = V.verify(cart(0.2), payload_kg=0.0, at="weight", poses=0)["checks"]["tip"]["rows"][0]
    assert loaded["margin_start_mm"] < bare["margin_start_mm"]


@pytest.mark.parametrize("reach,stands", [(0.16, True), (0.19, True), (0.23, False), (0.27, False)])
def test_tip_over_agrees_with_a_settled_simulation_on_both_sides_of_the_edge(reach, stands):
    design = cart(reach, "servo_m")
    margin = V.verify(design, poses=0)["checks"]["tip"]["rows"][0]["margin_start_mm"]
    assert (margin > 0) == stands and abs(margin) < 40  # near the edge, on the side expected
    robot = V.Robot(design)
    model, data = robot.model, robot.data
    for _ in range(1500):  # 3 s of the same compiled model resting on the bench
        mujoco.mj_step(model, data)
    tilt = math.degrees(math.acos(min(1.0, data.xmat[robot.root_body["deck"]].reshape(3, 3)[2, 2])))
    assert (tilt < 1.0) == stands


def test_support_margin_of_simple_shapes():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert V.support_margin(square, (0.5, 0.5)) == pytest.approx(0.5)
    assert V.support_margin(square, (0.9, 0.5)) == pytest.approx(0.1)
    assert V.support_margin(square, (1.3, 0.5)) == pytest.approx(-0.3)
    assert V.support_margin(np.array([[0.0, 0.0], [1.0, 0.0]]), (0.5, 0.2)) == pytest.approx(-0.2)  # two wheels: a line


# -- printed parts ------------------------------------------------------------------------------------------


def test_section_properties_of_a_rectangle_and_a_sliced_box():
    area, centroid, second, corners = V.section_properties([np.array([[1.0, 1.0], [1.012, 1.0], [1.012, 1.018], [1.0, 1.018]])])
    assert area == pytest.approx(0.012 * 0.018)
    assert centroid == pytest.approx([1.006, 1.009])
    assert second == pytest.approx(np.diag([0.018 * 0.012**3 / 12, 0.012 * 0.018**3 / 12]), rel=1e-6, abs=1e-15)
    assert np.abs(corners).max(axis=0) == pytest.approx([0.006, 0.009])


def test_a_printed_jaw_is_a_cantilever_under_the_grip_force():
    """A 12 x 18 mm printed bar, 60 mm long, on a jaw of gripper_s (30 N): root stress F L c / I and
    tip bend F L^3 / (3 E I), with the thin side in the closing direction."""
    def hand(material):
        bar = {"type": "box", "size": [0.012, 0.018, 0.06], "pos": [0, 0, 0.03]}  # a finger's X is the closing direction
        return {
            "name": "printed jaws",
            "parts": [
                BASE,
                {"id": "mast", "type": "beam", "length": 0.1, "attach": {"to": "base.top"}},
                {"id": "hand", "type": "gripper_s", "attach": {"to": "mast.end"}, "init": 0.05},
                {"id": "jl", "type": "printed", "material": material, "shapes": [bar], "attach": {"to": "hand.jaw_l"}},
                {"id": "jr", "type": "printed", "material": material, "shapes": [bar], "attach": {"to": "hand.jaw_r"}},
            ],
        }

    force, length, inertia = 30.0, 0.06, 0.018 * 0.012**3 / 12
    for material in ("pla", "tpu"):
        check = V.verify(hand(material), poses=0)["checks"]["printed"]
        row = check["rows"][0]
        assert row["part"] == "jl" and row["section_mm2"] == pytest.approx(12 * 18, rel=1e-3)
        assert row["stress_mpa"] == pytest.approx(force * length * 0.006 / inertia / 1e6, rel=0.02)  # the weight of the bar adds a little
        assert row["tip_bend_mm"] == pytest.approx(1000 * force * length**3 / (3 * kit.STRUCTURAL[material]["youngs"] * inertia), rel=1e-3)
    assert check["status"] == "WARN" and any("print it in pla" in fix for fix in check["fixes"])  # a tpu jaw bends away
    assert len(check["fixes"]) == 2  # one line per jaw


# -- the shipped designs and the command line ---------------------------------------------------------


@pytest.mark.parametrize("name", ["t1_reach", "t3_lid", "t5_pour"])
def test_reference_designs_verify(name, capsys):
    path = ROOT / "reference" / name / "design.json"
    result = V.verify(json.loads(path.read_text()), payload_kg=0.1)
    assert result["verdict"] in ("PASS", "WARN", "FAIL")
    assert json.loads(json.dumps(result)) == result  # plain data
    assert result == V.verify(json.loads(path.read_text()), payload_kg=0.1)  # deterministic
    text = V.report(result)
    for check in ("1 joint holding loads", "2 frame stiffness and strength", "3 first natural frequency", "4 tip-over", "5 printed parts", "6 end effector hold", "VERDICT:"):
        assert check in text
    assert chr(0x2014) not in text  # no em dashes in user-facing text
    assert cli.main(["verify", str(path), "--payload", "0.1"]) == 0
    printed = capsys.readouterr().out
    assert "VERDICT:" in printed and "[PASS]" in printed
    assert cli.main(["verify", str(path), "--payload", "0.1", "--poses", "8", "--seed", "3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["poses"]["sampled"] == 8


def test_verify_never_touches_the_simulation_allowance(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["verify", str(ROOT / "reference" / "t5_pour" / "design.json"), "--payload", "0.2"]) == 0
    capsys.readouterr()
    assert not (tmp_path / ".rbb").exists()


def test_load_point_choice_and_errors(tmp_path, capsys):
    design = json.loads((ROOT / "reference" / "t5_pour" / "design.json").read_text())
    picked = V.verify(design, poses=0)
    assert [p["at"] for p in picked["load_points"]] == ["hand"] and "end effector" in picked["load_points_picked"]
    given = V.verify(design, at="boom.end", poses=0)
    assert [p["at"] for p in given["load_points"]] == ["boom.end"]
    # a bare arm has no end effector: the far end of its last beam is taken
    bare = V.verify(servo_arm(0.3), poses=0)
    assert [(p["at"], p["what"]) for p in bare["load_points"]] == [("arm", "far end of the beam")]
    assert bare["load_points"][0]["position_m"] == V.verify(servo_arm(0.3), at="arm.end", poses=0)["load_points"][0]["position_m"]
    two = {"name": "two", "parts": [BASE, {"id": "m", "type": "beam", "length": 0.2, "attach": {"to": "base.top"}}, {"id": "c1", "type": "vacuum_cup", "attach": {"to": "m.+x"}}, {"id": "c2", "type": "vacuum_cup", "attach": {"to": "m.end"}}]}
    assert sorted(p["at"] for p in V.verify(two, poses=0)["load_points"]) == ["c1", "c2"]
    with pytest.raises(V.VerifyError, match="not a part"):
        V.verify(design, at="nothing")
    with pytest.raises(V.VerifyError, match="has no port"):
        V.verify(design, at="boom.top")
    with pytest.raises(V.VerifyError, match="does not assemble"):
        V.verify({"name": "broken", "parts": [{"id": "a", "type": "beam", "attach": {"to": "b.end"}}]})
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert cli.main(["verify", str(bad)]) == 1
    assert cli.main(["verify", str(ROOT / "reference" / "t5_pour" / "design.json"), "--at", "nothing"]) == 2
    capsys.readouterr()
