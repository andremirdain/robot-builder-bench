"""Pouring one plate, judged exactly as on the main track.

The plate task of this track (``t6_plate``) is the episode of ``wetlab_bench``: the same bench, dish,
flask and flame, the same start quantities per seed, the same 14 rules with the same numbers, the
same monitor, the same seeds and the same score card. Only the robot differs: there two stock arms,
here whatever was built from the kit.

Nothing here restates a rule or a number. They are imported:

* ``RULES``, ``RuleSpec`` and ``RuleMonitor`` from ``wetlab_bench.rules``: what is judged and how;
* ``CellLayout`` from ``wetlab_bench.workcell``: where the dish, the flask and the flame stand;
* ``wetlab_bench.labware``: the scene itself (bench, dish, flask, lamp);
* ``TIME_LIMIT_S``, ``STAND_S``, ``DEV_SEEDS`` and ``HELD_OUT_SEEDS`` from ``wetlab_bench.policy``;
* ``time_score``, ``result_record``, ``ScoreSpec``, ``ceiling`` and the keys of a result file from
  ``wetlab_bench.score``: what a submission's plates are worth once time is counted, the most
  anything can score, and how a result file is laid out;
* the measuring code (positions, tilt, speed, the pouring lip, millilitres, the contact scan) from
  ``Workcell`` itself, run on this track's model by ``KitCell``.

What this file adds is the one thing the main track cannot know: which parts of a kit-built robot
are "the gripper" and what "the arms" are (``KitCell.owner_of``).
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from robot_builder.kit import CATALOGUE
from wetlab_bench import labware as bench_labware
from wetlab_bench.policy import DEV_SEEDS, HELD_OUT_SEEDS, STAND_S, TIME_LIMIT_S
from wetlab_bench import score as bench_score
from wetlab_bench.rules import RULES, RuleMonitor, RuleSpec
from wetlab_bench.score import EPISODE_KEYS, PAR_IN_SHORT, RESULT_KEYS, ScoreSpec, ceiling, in_words, result_record, time_score
from wetlab_bench.workcell import CONTROL_DT, CellLayout, Workcell

SPEC = RuleSpec()  # the main track's numbers, as it runs them
SCORE = ScoreSpec()  # the main track's par for the time score
LAYOUT = CellLayout()  # the main track's bench
AGAR_ML = 150.0  # ``Workcell``'s default amount of agar in the flask
AGAR_TOLERANCE = 0.03  # the flask starts within this fraction of it, as in ``Workcell.__init__``

# ``EPISODE_KEYS`` (one episode of a result file) and ``RESULT_KEYS`` (the time score at its top level) are the main track's.
# How this track's episode endings read in the main track's words. Endings the main track cannot
# have (a design that fell off the bench, a controller over its time budget) keep their own name.
ENDED = {"controller_done": "policy_finished", "controller_error": "policy_error", "time_limit": "time_limit", "physics_unstable": "physics_unstable"}

# Rules 7, 8, 13 and 14 speak of "a gripper", "fingertips" and "the arms". On a kit-built robot:
GRIPPING_FAMILY = "end effector"  # grippers with their jaws, fingers and vacuum cups ...
GRIPPING_TYPES = ("printed",)  # ... and printed parts, the kit's material for custom fingers, hooks and cradles
FOOTING_FAMILY = "locomotion"  # wheels and casters: what a free-standing design stands on

KIT_READING = (
    "The rule texts are the main track's, word for word; where they say \"gripper\", \"fingertips\" and \"arms\", read them for a kit-built robot as follows.",
    f"**Gripper, fingertips**: every part of the kit's *{GRIPPING_FAMILY}* family (`gripper_s`, `gripper_w`, the three finger types, `vacuum_cup`) and every `printed` part. "
    "Only these may touch the dish, its lid or the flask (rule 8), and what they put on the dish or its lid counts towards the crush limit (rule 7). "
    "A vacuum cup sealed to a lid is holding it: the plate is not closed, and the lid not released, until the seal is let go (rule 13).",
    "**An arm**: one root part (`base_plate`, `scale` or `chassis`) with everything attached to it. Two roots are two arms, and they may not hit each other; "
    "within one arm, a gripping part pressing on a part that is not one counts the same way (rule 8), as it does for a stock arm's fingers against its own links.",
    f"**Hitting the bench**: any part pressing on the bench top with more than the limit breaks rule 8, except the *{FOOTING_FAMILY}* parts (`wheel_drive`, `caster`) "
    "a free-standing design stands on. A bolted root does not press on the bench. Wheels and casters are not gripping parts: they may not push labware either.",
)


def seed_scene(seed: int, layout: CellLayout = LAYOUT) -> dict:
    """What a seed fixes, drawn in the order ``Workcell.__init__`` draws it, so that seed N is the same bench on both tracks:
    where the dish and the flask stand, the seed of the liquid model (the agar's start temperature) and how much agar there is."""
    rng = np.random.default_rng(seed)
    jitter = lambda xy: (float(xy[0] + rng.uniform(-1, 1) * layout.jitter_m), float(xy[1] + rng.uniform(-1, 1) * layout.jitter_m))  # noqa: E731
    dish_xy, flask_xy = jitter(layout.dish_xy), jitter(layout.flask_xy)
    liquid_seed = int(rng.integers(1 << 30))
    agar_scale = float(1 + rng.uniform(-AGAR_TOLERANCE, AGAR_TOLERANCE))
    return {"dish_xy": dish_xy, "flask_xy": flask_xy, "flame_xy": tuple(layout.flame_xy), "liquid_seed": liquid_seed, "agar_scale": agar_scale}


def scene_layout(scene: dict, layout: CellLayout = LAYOUT) -> bench_labware.SceneLayout:
    """The scene ``Workcell`` builds, without its arms."""
    return bench_labware.SceneLayout(bench_size=layout.bench_size, dishes=(bench_labware.DishStart(0, scene["dish_xy"]),), flask_xy=scene["flask_xy"], lamp_xy=scene["flame_xy"])


def flask_payload_kg() -> float:
    """What a robot carries on this task: the flask with its agar. The load of the hardware check on a score card."""
    from wetlab_arena.spec import ProtocolSpec, WetlabSpec

    flask = WetlabSpec(protocol=ProtocolSpec(num_plain_plates=1, num_additive_plates=0, agar_volume_ml=AGAR_ML)).flask
    return round(flask.glass_mass_kg + bench_labware.flask_contents_inertia(flask, AGAR_ML)[0], 3)


def rule_list(spec: RuleSpec = SPEC) -> list:
    """The rules as the main track hands them to a policy (``wetlab_bench.policy.describe``)."""
    texts = spec.texts()
    return [{"id": rule, "judged": when, "text": texts[rule]} for rule, when, _ in RULES]


def rules_markdown(spec: RuleSpec = SPEC) -> str:
    """The table ``python -m wetlab_bench rules --markdown`` prints."""
    texts = spec.texts()
    lines = ["| # | Rule | Judged | Id |", "|---|---|---|---|"]
    lines += [f"| {index} | {texts[rule]} | {'all through' if when == 'during' else 'at the end'} | `{rule}` |" for index, (rule, when, _) in enumerate(RULES, 1)]
    return "\n".join(lines)


class KitCell:
    """What ``RuleMonitor`` reads, measured on a kit-built robot's episode.

    The monitor was written against ``Workcell``. This is the same surface on this track's model,
    and wherever the scene allows it is ``Workcell``'s own code, taken from the class and run here.
    """

    pos, axis, tilt_deg, speed = Workcell.pos, Workcell.axis, Workcell.tilt_deg, Workcell.speed
    dish_ml, flask_ml, spilled_ml, flow_ml_s, lid_seated = Workcell.dish_ml, Workcell.flask_ml, Workcell.spilled_ml, Workcell.flow_ml_s, Workcell.lid_seated
    flask_lip, touching = Workcell.flask_lip, Workcell.touching
    _scan_contacts = Workcell._scan_contacts

    def __init__(self, episode):
        self.episode = episode
        m = self.model = episode.model
        self.data, self.liquid, self.spec = episode.data, episode.liquid, episode.scene.spec
        self.flame_xy = tuple(episode.scene.layout.lamp_xy)
        self.base_body, self.lid_body, self.flask_body = m.body(bench_labware.base_name(0)).id, m.body(bench_labware.lid_name(0)).id, m.body("flask").id
        self.lamp_body = m.body("alcohol_lamp").id
        design = episode.design
        self._root = {part_id: self._root_of(design, part_id) for part_id in design.parts}
        self.gripping = {part_id for part_id, part in design.parts.items() if CATALOGUE[part.type].family == GRIPPING_FAMILY or part.type in GRIPPING_TYPES}
        self.footing = {part_id for part_id, part in design.parts.items() if CATALOGUE[part.type].family == FOOTING_FAMILY}
        self.geom_owner = [self.owner_of(g) for g in range(m.ngeom)]
        # The same table with the footing counted as bench, for the one question "what else presses on the bench".
        self._footing_as_bench = [("world",) if self._part(g) in self.footing else owner for g, owner in enumerate(self.geom_owner)] if self.footing else None
        self.contacts: dict = {}

    @property
    def time(self) -> float:
        return self.episode.time

    @staticmethod
    def _root_of(design, part_id: str) -> str:
        part = design.parts[part_id]
        while part.attach is not None and part.attach.parent in design.parts:
            part = design.parts[part.attach.parent]
        return part.id

    def _part(self, geom: int) -> str | None:
        owner = self.episode.geom_owner[geom]
        return owner[1] if owner[0] == "robot" else None

    def owner_of(self, geom: int) -> tuple:
        """Whose geom this is, in the monitor's words: ("robot", arm, is a gripping surface) or a piece of labware, the lamp or the bench.

        ``Workcell._owner`` answers the same question for the stock arms: there an arm is "pour" or
        "lid" and its gripping surfaces are its finger bodies. Here an arm is a root part with all
        that is attached to it, and its gripping surfaces are the parts in ``self.gripping``.
        """
        part = self._part(geom)
        if part is not None:
            return ("robot", self._root.get(part, part), part in self.gripping)
        body = int(self.model.geom_bodyid[geom])
        for name, labware_body in (("base", self.base_body), ("lid", self.lid_body), ("flask", self.flask_body), ("lamp", self.lamp_body)):
            if body == labware_body:
                return (name,)
        return ("world",)

    def scan(self) -> None:
        """This control step's contacts, by ``Workcell``'s scan. Two things a stock arm does not have are added to it."""
        self._scan_contacts()
        if self._footing_as_bench is not None:
            # Wheels and casters stand on the bench: that is not a collision. Everything else of the robot against the bench is.
            contacts, owners = self.contacts, self.geom_owner
            self.geom_owner = self._footing_as_bench
            self._scan_contacts()
            pressing = {key: value for key, value in self.contacts.items() if self._robot_on_bench(key)}
            self.geom_owner = owners
            self.contacts = {**{key: value for key, value in contacts.items() if not self._robot_on_bench(key)}, **pressing}
        # A vacuum cup holds by a seal, which is not a contact; what it holds it touches, and what it presses counts.
        episode = self.episode
        for cup in episode.cups:
            if cup["sealed"] is None:
                continue
            part = cup["drive"]["info"].part
            a, b = (episode._owner_of_face(cup["sealed"])[0],), ("robot", self._root.get(part, part), True)
            press = max(-float(cup["pull"]), 0.0)
            largest, total = self.contacts.get((a, b), (0.0, 0.0))
            self.contacts[(a, b)] = (max(largest, press), total + press)

    @staticmethod
    def _robot_on_bench(key: tuple) -> bool:
        a, b = key
        return {a[0], b[0]} == {"robot", "world"} and not (a if a[0] == "robot" else b)[2]


class PlateJudge:
    """One episode's monitor: ``RuleMonitor`` on a ``KitCell``, driven as ``Workcell`` drives it."""

    def __init__(self, episode=None, spec: RuleSpec = SPEC, cell=None):
        """``cell`` replaces the view of ``episode`` with anything that offers the same surface (the tests hand in a stand-in bench)."""
        self.cell = cell if cell is not None else KitCell(episode)
        self.monitor = RuleMonitor(spec, self.cell)

    def begin(self) -> None:
        """After the scene has settled: as ``Workcell.place_arms`` ends."""
        self.cell.scan()
        self.cell.episode._step_liquid()
        self.monitor.begin()

    def update(self) -> None:
        """Once per control step, after physics and the liquid model: as ``Workcell.step`` ends."""
        self.cell.scan()
        self.monitor.update()

    def report(self) -> dict:
        """The monitor's report, with the count ``wetlab_bench.policy.run_policy`` adds."""
        report = self.monitor.report()
        report["rules_kept"] = sum(rule["ok"] for rule in report["rules"])
        return report


def episode_card(seed: int, report: dict, ended: str, error: str = "") -> dict:
    """One episode as a main-track result file holds it."""
    row = {**report, "seed": int(seed), "ended": ENDED.get(ended, ended), "error": error}
    return {key: row[key] for key in EPISODE_KEYS}


def score_card(policy: str, episodes: list, builder: dict, score: ScoreSpec | None = None) -> dict:
    """A result file as the main track writes it: ``wetlab_bench.score.result_record`` (``policy``, ``accepted``, the
    time score, ``episodes``), then everything that exists only on this track under the one key ``builder``.

    The time score is computed there and nowhere else, from ``passed`` and ``measured["sim_seconds"]`` of each episode.
    An episode's seconds are the monitor's (``RuleMonitor.report``), so they mean what they mean on the main track:
    bench time from the start of the episode to the judging of the plate, the time it stands included."""
    return {**result_record(policy, episodes, score), "builder": builder}


def time_score_formula(score: ScoreSpec = SCORE) -> list:
    """The formula of the time score as the main track's brief prints it: the indented lines of ``wetlab_bench.score``'s
    own description, with par as its number."""
    lines = [line.strip() for line in (bench_score.__doc__ or "").splitlines() if line.startswith("    ") and " = " in line]
    return [line.replace("par_plates_per_hour", f"{score.par_plates_per_hour:g}") for line in lines]


def time_score_markdown(score: ScoreSpec = SCORE) -> str:
    """The time score in a brief, said as the main track's brief says it (``wetlab_bench.brief``, version "timed"). Every
    number and the sentence about par are read from ``wetlab_bench.score``; nothing is computed here."""
    par, most = score.par_plates_per_hour, ceiling(score)  # the most: a plate that took no time at all but its stand
    capped = f", a time score of {most['time_score']:.2f}" if most["time_score"] < 1 else ""
    return "\n".join(
        [
            f"Your final design and controller are run on the main track's held-out seeds ({len(HELD_OUT_SEEDS)} of them), one plate per seed. The headline "
            "is the **time score**: accepted plates per hour of bench time, as a fraction of par. It is computed by the main track's one function "
            "(`wetlab_bench.score.time_score`) from the episodes of the result file.",
            "",
            "```",
            *time_score_formula(score),
            "```",
            "",
            f"* `accepted_plates` is how many of those plates were accepted, which takes all {len(RULES)} rules. A rejected plate earns nothing, however fast "
            "it was made and however many rules it kept.",
            "* `total_bench_seconds` is the simulated time of all those episodes added up, accepted or not: time spent on a rejected plate is still spent. "
            f"An episode's time runs from its start until it ends (your controller says `done`, the {TIME_LIMIT_S:g} s limit is reached, or your code fails), "
            f"plus the {STAND_S:g} s the plate then stands. It is `measured.sim_seconds` in the result file, read from the same clock by the same monitor as on the main track.",
            "* With no plate accepted the score is 0. A design that is refused before the episode has no episodes at all: no plates, no bench time, 0.",
            f"* Par is {par:g} plates per hour: {PAR_IN_SHORT}.",
            f"* The clock includes the fixed {STAND_S:g} s every poured plate must stand before it is judged, so no robot can make more than "
            f"{most['plates_per_hour']:.0f} plates per hour here{capped}.",
            f"* The result file carries `{'`, `'.join(RESULT_KEYS)}` at its top level, as a main-track result file does.",
        ]
    )


def checklist(card: dict) -> str:
    """One episode's verdict in the words ``python -m wetlab_bench eval`` prints."""
    lines = [f"  {'ok  ' if rule['ok'] else 'FAIL'} {rule['rule']:17s} {rule['text']}" + ("" if rule["ok"] else f"  -> {rule['detail']} (at {rule['t']} s)") for rule in card["rules"]]
    ending = card["ended"] + (f": {card['error']}" if card["error"] else "")
    lines.append(f"seed {card['seed']}: {'PLATE ACCEPTED' if card['passed'] else 'plate rejected'}, {card['rules_kept']} of {len(card['rules'])} rules kept, ended by {ending}" + ("" if card["passed"] else f"; broke {', '.join(card['broken'])}"))
    return "\n".join(lines)


def task_info(spec: RuleSpec = SPEC, layout: CellLayout = LAYOUT) -> dict:
    """What a controller is told about the plate task beyond positions and labware: the main track's ``describe`` keys."""
    return {
        "control_dt_s": CONTROL_DT,
        "stand_s": STAND_S,
        "target_ml": spec.target_ml,
        "accepted_ml": list(spec.fill_window_ml),
        "agar_ml": AGAR_ML,
        "agar_ml_tolerance": AGAR_TOLERANCE,
        "flame_xy": list(layout.flame_xy),
        "lamp": {"radius": bench_labware.LAMP_RADIUS_M, "height": bench_labware.LAMP_HEIGHT_M},
        "rules": rule_list(spec),
        "numbers": asdict(spec),
    }


__all__ = ["DEV_SEEDS", "EPISODE_KEYS", "HELD_OUT_SEEDS", "LAYOUT", "RESULT_KEYS", "SCORE", "SPEC", "STAND_S", "TIME_LIMIT_S", "KitCell", "PlateJudge", "checklist", "episode_card", "in_words", "rule_list", "rules_markdown", "score_card", "seed_scene", "scene_layout", "task_info", "ceiling", "time_score", "time_score_formula", "time_score_markdown"]
