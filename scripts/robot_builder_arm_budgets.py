"""Cheapest arm with 3, 4, 5 and 6 driven axes, from servos and from joint modules, against each task's budget.

    python scripts/robot_builder_arm_budgets.py        (from the repository root, about half a minute)

Same geometry for both families (0.24 m upper arm, 0.19 m forearm, a small gripper with two flat
fingers), after the two six-axis showcase arms. Every joint is the smallest of its ladder whose
holding torque `verify` accepts at the worst sampled pose with 0.35 kg held in the hand, sized from
the hand back to the base: "holds" allows up to 100 % of the limit, "no warning" up to 60 %.
Prints a Markdown table. It changes nothing; prices and budgets are read from the kit and the tasks.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_builder import kit  # noqa: E402
from robot_builder import verify as hardware  # noqa: E402
from robot_builder.design import load_design  # noqa: E402
from robot_builder.tasks import TASKS  # noqa: E402

PAYLOAD_KG = 0.35
SERVO_LADDER = ["servo_s", "servo_m", "servo_l", "servo_xl"]
JOINT_LADDER = ["joint_s", "joint_m", "joint_l", "joint_xl"]
HAND = [
    {"id": "left", "type": "finger_flat", "attach": {"to": "hand.jaw_l"}},
    {"id": "right", "type": "finger_flat", "attach": {"to": "hand.jaw_r"}},
]


def width(joint: str) -> int:
    return round(kit.JOINTS[joint][0] * 1000)


def joint_arm(sizes: dict) -> list:
    axes = list(sizes)
    parts = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.12, 0.0], "yaw": 0}},
        {"id": "pedestal", "type": "tube", "size": width(sizes["pan"]), "length": 0.06, "attach": {"to": "base.top"}},
        {"id": "pan", "type": sizes["pan"], "attach": {"to": "pedestal.end"}},
        {"id": "shoulder", "type": sizes["shoulder"], "attach": {"to": "pan.horn", "with": "side", "roll": 90}, "init": 0.44},
        {"id": "upper", "type": "arm_link", "size": width(sizes["shoulder"]), "far": width(sizes["elbow"]), "length": 0.24, "attach": {"to": "shoulder.horn", "with": "a-"}},
        {"id": "elbow", "type": sizes["elbow"], "attach": {"to": "upper.b-"}, "init": -1.57},
    ]
    far = width(sizes["wrist1"]) if "wrist1" in sizes else 50
    parts.append({"id": "fore", "type": "arm_link", "size": width(sizes["elbow"]), "far": far, "length": 0.19, "attach": {"to": "elbow.horn", "with": "a-"}})
    last = "fore.end"
    if "wrist1" in axes:
        parts.append({"id": "wrist1", "type": sizes["wrist1"], "attach": {"to": "fore.b-"}, "init": -0.44})
        last = "wrist1.horn"
    if "wrist2" in axes:
        parts.append({"id": "wrist2", "type": sizes["wrist2"], "attach": {"to": "wrist1.horn", "with": "side"}, "init": -1.571})
        last = "wrist2.horn"
    if "wrist3" in axes:
        parts.append({"id": "wrist3", "type": sizes["wrist3"], "attach": {"to": "wrist2.horn", "with": "side"}})
        last = "wrist3.horn"
    return [*parts, {"id": "hand", "type": "gripper_s", "attach": {"to": last}}, *HAND]


def servo_arm(sizes: dict) -> list:
    axes = list(sizes)
    parts = [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.12, 0.0], "yaw": 0}},
        {"id": "pan", "type": sizes["pan"], "attach": {"to": "base.top"}},
        {"id": "mast", "type": "beam", "section": 40, "length": 0.08, "attach": {"to": "pan.horn"}},
        {"id": "shoulder", "type": sizes["shoulder"], "attach": {"to": "mast.end", "with": "side", "roll": 90}, "init": 0.35},
        {"id": "upper", "type": "beam", "section": 40, "length": 0.24, "attach": {"to": "shoulder.arm"}},
        {"id": "elbow", "type": sizes["elbow"], "attach": {"to": "upper.end", "with": "side"}, "init": 1.35},
        {"id": "fore", "type": "beam", "section": 30, "length": 0.19, "attach": {"to": "elbow.arm"}},
    ]
    last = "fore.end"
    if "roll" in axes:
        parts.append({"id": "roll", "type": sizes["roll"], "attach": {"to": last}})
        last = "roll.horn"
    if "pitch" in axes:
        parts.append({"id": "pitch", "type": sizes["pitch"], "attach": {"to": last, "with": "side"}, "init": 0.8})
        last = "pitch.arm"
    if "twist" in axes:
        parts.append({"id": "twist", "type": sizes["twist"], "attach": {"to": last}})
        last = "twist.horn"
    return [*parts, {"id": "hand", "type": "gripper_s", "attach": {"to": last}}, *HAND]


LAYOUTS = {
    "joint modules": (joint_arm, JOINT_LADDER, {3: ["pan", "shoulder", "elbow"], 4: ["pan", "shoulder", "elbow", "wrist1"], 5: ["pan", "shoulder", "elbow", "wrist1", "wrist2"], 6: ["pan", "shoulder", "elbow", "wrist1", "wrist2", "wrist3"]}),
    "servos": (servo_arm, SERVO_LADDER, {3: ["pan", "shoulder", "elbow"], 4: ["pan", "shoulder", "elbow", "pitch"], 5: ["pan", "shoulder", "elbow", "roll", "pitch"], 6: ["pan", "shoulder", "elbow", "roll", "pitch", "twist"]}),
}


def checked(build, sizes):
    source = {"name": "arm", "parts": build(sizes)}
    design, issues = load_design(source)
    if design is None or any(i.severity == "error" for i in issues):
        raise SystemExit(f"{sizes}: {[str(i) for i in issues]}")
    report = hardware.verify(source, payload_kg=PAYLOAD_KG, at="hand")
    rows = {row["joint"]: row for row in report["checks"]["joints"]["rows"]}
    return design, issues, report, rows


def size_arm(build, ladder, axes, most_use: float):
    sizes = {axis: ladder[0] for axis in axes}
    for axis in reversed(axes):  # the hand end first: what a joint carries does not depend on the joints nearer the base
        for candidate in ladder:
            sizes[axis] = candidate
            design, issues, report, rows = checked(build, sizes)
            if rows[axis]["use"] <= most_use:
                break
        else:
            return None
    return sizes, design, issues, report, rows


def main():
    budgets = {task.id: task.budget for task in TASKS.values()}
    out = []
    for family, (build, ladder, layouts) in LAYOUTS.items():
        for count, axes in layouts.items():
            for label, most in (("holds", 1.0), ("no warning", 0.6)):
                found = size_arm(build, ladder, axes, most)
                if found is None:
                    out.append({"family": family, "axes": count, "sizing": label, "cost": None})
                    continue
                sizes, design, issues, report, rows = found
                out.append(
                    {
                        "family": family,
                        "axes": count,
                        "sizing": label,
                        "joints": [sizes[a].split("_")[1] for a in axes],
                        "cost": round(design.cost, 2),
                        "mass_kg": round(design.mass, 2),
                        "worst_use": round(max(rows[a]["use"] for a in axes), 2),
                        "verify": report["verdict"],
                        "failing_checks": [name for name, check in report["checks"].items() if check.get("status") == "FAIL"],
                        "warnings": [str(i) for i in issues],
                        "fits": [task for task, budget in budgets.items() if design.cost <= budget],
                    }
                )
    print("budgets: " + ", ".join(f"{task} ${budget:.0f}" for task, budget in budgets.items()))
    print("| drives | axes | sizing | joints, base to hand | cost | mass | worst joint use | verify | tasks whose budget it fits |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in out:
        if row["cost"] is None:
            print(f"| {row['family']} | {row['axes']} | {row['sizing']} | no size of the ladder is enough | | | | | |")
            continue
        verdict = row["verify"] + (" (" + ", ".join(row["failing_checks"]) + ")" if row["failing_checks"] else "")
        print(f"| {row['family']} | {row['axes']} | {row['sizing']} | {' '.join(row['joints'])} | ${row['cost']:.2f} | {row['mass_kg']} kg | {row['worst_use']:.2f} | {verdict} | {', '.join(t.split('_')[0] for t in row['fits']) or 'none'} |")


if __name__ == "__main__":
    main()
