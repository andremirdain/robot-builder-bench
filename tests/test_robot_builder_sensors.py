"""The scanning lidar, the depth camera, the inertial unit and the six-axis force/torque sensor read what
the scene says they should, in the frames the kit documents."""

import math
import time

import numpy as np
import pytest

from robot_builder.design import load_design
from robot_builder.episode import Episode
from robot_builder.kit import LIDAR_RAYS, build_part
from robot_builder.tasks import get_task

G = 9.81
POST = [  # a 40 mm post standing 0.3 m in front of the sensor's base plate, a little to its left
    {"id": "far", "type": "base_plate", "mount": {"xy": [0.5, 0.05], "yaw": 0}},
    {"id": "post", "type": "beam", "section": 40, "length": 0.2, "attach": {"to": "far.top"}},
]


def settle(parts: list, seconds: float = 0.4) -> tuple[Episode, dict]:
    design, issues = load_design({"name": "sensor test", "parts": parts})
    assert design is not None and not issues, issues
    episode = Episode(get_task("t1_reach"), design, 0)
    assert not episode.start_issues(), episode.start_issues()
    episode._physics(int(seconds / episode.model.opt.timestep))
    return episode, episode._read_sensors()


def test_lidar_ranges_a_post_and_nothing_else():
    parts = [{"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.05], "yaw": 0}}, {"id": "scan", "type": "lidar", "attach": {"to": "base.top"}}, *POST]
    _, readings = settle(parts)
    scan = readings["scan"]
    assert len(scan["ranges"]) == LIDAR_RAYS and scan["angle_step_deg"] == pytest.approx(2.0)
    ranges = np.array(scan["ranges"])
    assert ranges[0] == pytest.approx(0.5 - 0.2 - 0.02, abs=0.03)  # straight ahead along +X: the near face of the post
    assert ranges[LIDAR_RAYS // 2] == 0.0 and ranges[LIDAR_RAYS // 4] == 0.0  # behind and to the side: no return
    seen = np.flatnonzero(ranges)
    assert set(seen) <= {LIDAR_RAYS - 3, LIDAR_RAYS - 2, LIDAR_RAYS - 1, 0, 1, 2, 3}  # the post is 8 degrees wide from there


def test_lidar_turns_with_its_mount():
    parts = [{"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.05], "yaw": 90}}, {"id": "scan", "type": "lidar", "attach": {"to": "base.top"}}, *POST]
    _, readings = settle(parts)
    ranges = np.array(readings["scan"]["ranges"])
    k = int(np.flatnonzero(ranges)[np.argmin(ranges[np.flatnonzero(ranges)])])
    assert abs(k * 2.0 - 270.0) <= 4.0  # turned a quarter turn to the left, the post is now on the sensor's right


def test_depth_camera_images_the_post_the_bench_and_the_empty_air():
    parts = [{"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}}, {"id": "eye", "type": "depth_camera", "tilt": 90, "attach": {"to": "base.top"}}, *POST]
    _, readings = settle(parts)
    frame = readings["eye"]
    depth = np.array(frame["depth"])
    assert depth.shape == (frame["rows"], frame["columns"]) == (24, 32)
    glass = 0.2 + 0.0115  # the front glass of a camera looking along +X
    post = np.argwhere(np.abs(depth - (0.5 - 0.02 - glass)) < 0.006)
    assert len(post) >= 20, "the face of the post is in the image at its true distance"
    assert post[:, 1].mean() < 15.5, "the post stands to the camera's left, so in the left half of the image"
    assert depth[0, -1] == 0.0, "top right: empty air, no return"
    assert 0.07 <= depth[-1, 16] < 0.2, "bottom centre: the bench top, close by"
    assert np.all(np.diff(depth[-4:, 28]) < 0), "the bench comes nearer towards the bottom of the image"


def test_depth_camera_looking_up_sees_nothing():
    parts = [{"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}}, {"id": "eye", "type": "depth_camera", "attach": {"to": "base.top"}}]
    _, readings = settle(parts)
    assert not np.any(np.array(readings["eye"]["depth"]))


def test_imu_reads_gravity_in_its_own_axes_and_no_turning():
    flat = [{"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}}, {"id": "unit", "type": "imu", "attach": {"to": "base.top"}}]
    _, readings = settle(flat)
    assert readings["unit"]["accel"] == pytest.approx([0.0, 0.0, G], abs=0.15)
    assert readings["unit"]["gyro"] == pytest.approx([0.0, 0.0, 0.0], abs=0.02)
    side = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
        {"id": "post", "type": "beam", "section": 40, "length": 0.15, "attach": {"to": "base.top"}},
        {"id": "unit", "type": "imu", "attach": {"to": "post.+x"}},
    ]
    _, readings = settle(side)
    accel = np.array(readings["unit"]["accel"])
    assert abs(accel[2]) < 0.15 and np.linalg.norm(accel) == pytest.approx(G, abs=0.2)  # its +Z is level now


def test_force_torque_reads_the_weight_it_carries_and_its_moment():
    beam = build_part("beam", {"length": 0.3, "section": 40})
    half = build_part("force_torque", {}).groups["out"]
    carried = sum(beam.groups.values()) + half
    upright = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
        {"id": "wrist", "type": "force_torque", "attach": {"to": "base.top"}},
        {"id": "mast", "type": "beam", "section": 40, "length": 0.3, "attach": {"to": "wrist.out"}},
    ]
    _, readings = settle(upright)
    force, torque = np.array(readings["wrist"]["force"]), np.array(readings["wrist"]["torque"])
    assert force[2] == pytest.approx(-carried * G, abs=0.3), "a weight standing on it presses the faces together: negative"
    assert np.abs(force[:2]).max() < 0.3 and np.abs(torque).max() < 0.03
    level = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
        {"id": "post", "type": "beam", "section": 40, "length": 0.15, "attach": {"to": "base.top"}},
        {"id": "wrist", "type": "force_torque", "attach": {"to": "post.+x"}},
        {"id": "arm", "type": "beam", "section": 40, "length": 0.3, "attach": {"to": "wrist.out"}},
    ]
    _, readings = settle(level)
    force, torque = np.array(readings["wrist"]["force"]), np.array(readings["wrist"]["torque"])
    lever = sum(beam.groups.values()) * (0.010 + 0.15) + half * 0.005  # from the sensing plane between the two halves
    assert abs(force[2]) < 0.3 and np.linalg.norm(force) == pytest.approx(carried * G, abs=0.3)
    assert np.linalg.norm(torque) == pytest.approx(lever * G, abs=0.03)


def test_a_machine_with_every_new_sensor_still_runs_at_a_usable_speed():
    parts = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
        {"id": "stand", "type": "beam", "section": 40, "length": 0.15, "attach": {"to": "base.top"}},
        {"id": "scan", "type": "lidar", "attach": {"to": "stand.end"}},
        {"id": "eye", "type": "depth_camera", "tilt": 60, "attach": {"to": "stand.+x"}},
        {"id": "unit", "type": "imu", "attach": {"to": "stand.-x"}},
        *POST,
    ]
    episode, _ = settle(parts, 0.1)
    steps = int(1.0 / episode.model.opt.timestep)
    started = time.perf_counter()
    for _ in range(50):  # one simulated second of 20 ms control periods
        episode._physics(steps // 50)
        episode.time += steps // 50 * episode.model.opt.timestep
        episode._read_sensors()
    assert time.perf_counter() - started < 5.0


def over_the_dish(xy) -> list:
    """A level sensor held looking straight down; its beam meets the bench 0.12 m in front of the base plate's centre."""
    return [
        {"id": "base", "type": "base_plate", "mount": {"xy": [xy[0] - 0.12, xy[1] + 0.012], "yaw": 0}},
        {"id": "stand", "type": "beam", "section": 40, "length": 0.15, "attach": {"to": "base.top"}},
        {"id": "boom", "type": "beam", "section": 30, "length": 0.2, "attach": {"to": "stand.+x"}},
        {"id": "eye", "type": "level", "attach": {"to": "boom.-x"}},
    ]


def test_level_sensor_sees_the_agar_rise_in_the_dish():
    task = get_task("t5_pour")
    probe, _ = load_design({"name": "probe", "parts": over_the_dish((0.3, 0.5))})
    dish_xy = Episode(task, probe, 0).data.xpos[Episode(task, probe, 0).base_body[0]][:2]
    design, issues = load_design({"name": "level test", "parts": over_the_dish(dish_xy)})
    assert design is not None and not issues, issues
    episode = Episode(task, design, 0)
    site = episode.sensor_sites["eye"]
    k = episode.dish_ids[0]
    assert episode.data.site_xmat[site].reshape(3, 3)[:, 2] == pytest.approx([0, 0, -1], abs=1e-6)
    assert episode.data.site_xpos[site][:2] == pytest.approx(episode.data.xpos[episode.base_body[k]][:2], abs=0.002)
    dish = episode.scene.spec.dish
    floor = episode.data.xpos[episode.base_body[k]][2] + dish.base_floor_m
    empty = np.mean([episode._read_sensors()["eye"] for _ in range(20)])
    assert empty == pytest.approx(episode.data.site_xpos[site][2] - floor, abs=0.0003)
    episode.liquid.dish_volume[0, 0] = 20e-6
    episode.liquid.coverage[0, 0] = 1.0
    full = np.mean([episode._read_sensors()["eye"] for _ in range(20)])
    poured_ml = (empty - full) * dish.inner_area_m2 * 1e6
    assert poured_ml == pytest.approx(20.0, abs=0.5), "the drop in the reading times the dish area is the volume poured"
    one = episode._read_sensors()["eye"]
    assert abs(one - full) < 0.0005  # a single reading is good to a few tenths of a millimetre


def squeeze(gap: float) -> dict:
    parts = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
        {"id": "stand", "type": "beam", "section": 40, "length": 0.15, "attach": {"to": "base.top"}},
        {"id": "hand", "type": "gripper_s", "attach": {"to": "stand.+x"}, "init": 0.06},
        {"id": "fl", "type": "finger_tactile", "length": 0.10, "attach": {"to": "hand.jaw_l"}},
        {"id": "fr", "type": "finger_tactile", "length": 0.10, "attach": {"to": "hand.jaw_r"}},
        {"id": "far", "type": "base_plate", "mount": {"xy": [0.35, 0.0], "yaw": 0}},
        {"id": "post", "type": "beam", "length": 0.15, "attach": {"to": "far.top"}},  # a 20 mm post between the pads
    ]
    design, issues = load_design({"name": "squeeze", "parts": parts})
    assert design is not None and not issues, issues
    episode = Episode(get_task("t1_reach"), design, 0)
    assert not episode.start_issues(), episode.start_issues()
    episode._apply_commands({"hand": gap})
    readings = {}
    for _ in range(60):  # 1.2 s of 20 ms control periods
        episode._physics(int(0.02 / episode.model.opt.timestep))
        readings = episode._read_sensors()
    return readings


def test_tactile_fingers_read_the_grip_and_nothing_when_open():
    open_hand = squeeze(0.06)
    assert open_hand["fl"] < 0.3 and open_hand["fr"] < 0.3
    closed = squeeze(0.0)  # asked to close fully on a 20 mm post: the drive saturates at its 30 N per jaw
    limit = build_part("gripper_s", {}).actuator.force
    assert closed["fl"] == pytest.approx(limit, rel=0.15) and closed["fr"] == pytest.approx(limit, rel=0.15)
    gentle = squeeze(0.0196)  # 0.4 mm of squeeze: a light, measurable hold
    assert 0.2 < gentle["fl"] < limit * 0.8 and gentle["fl"] == pytest.approx(gentle["fr"], abs=1.5)
