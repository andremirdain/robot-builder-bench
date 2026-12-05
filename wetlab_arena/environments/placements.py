"""Where the robot and the bench stand, per embodiment family.

Kept free of Isaac Lab imports so that asset generators and plain-Python tools can use it.
Each entry is ``(robot position, bench-frame origin)`` in the environment frame, in metres; the
bench-frame origin is the bench top at the middle of the edge nearest the robot. All values are
[assumed] until an embodiment has been run in the simulator.

GR1: copied from Isaac Lab's own GR1T2 pouring task (contrib/pick_place/nutpour_gr1t2_base_env_cfg.py),
which has the root at z = 0.93 m, the table top at about 0.98 m and its objects 0.43-0.56 m ahead and
-0.33..+0.22 m to the side; the bench layout stays inside that envelope. Franka and DROID are guesses.
None has been checked for reach in simulation; override them from the environment config.
"""

PLACEMENTS = {
    "gr1": ((0.0, 0.0, 0.93), (0.20, 0.0, 0.98)),
    "franka": ((0.0, 0.0, 0.80), (0.20, 0.0, 0.80)),
    "droid": ((0.0, 0.0, 0.80), (0.20, 0.0, 0.80)),
}
DEFAULT_PLACEMENT = "gr1"
