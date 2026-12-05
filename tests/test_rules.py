"""The rule monitor on a stand-in bench: no simulator, no robot model, just the numbers the rules read."""

from types import SimpleNamespace

import numpy as np
import pytest

from wetlab_bench.rules import RULES, RuleMonitor, RuleSpec

BASE, LID, FLASK = 1, 2, 3
DT = 0.02


class Bench:
    """Just enough of ``Workcell`` for the monitor: a closed, filled plate next to the flame, flask back on the bench."""

    def __init__(self):
        self.time = 0.0
        self.flame_xy = (0.26, 0.0)
        self.base_body, self.lid_body, self.flask_body = BASE, LID, FLASK
        self.lid_seated = True
        self.positions = {BASE: np.array([0.34, 0.0, 0.0]), LID: np.array([0.34, 0.0, 0.004]), FLASK: np.array([0.50, 0.0, 0.0])}
        self.tilts = {BASE: 0.0, LID: 0.0, FLASK: 0.0}
        self.speeds = {BASE: 0.0, LID: 0.0, FLASK: 0.0}
        self.contacts = {}
        self.flow_ml_s = 0.0
        self.lip = np.array([0.33, 0.0, 0.10])
        self.dish_ml, self.spilled_ml, self.flask_ml = 20.0, 0.0, 130.0
        self.liquid = SimpleNamespace(coverage=np.array([[1.0]]), mean_pour_temperature=np.array([[52.0]]))

    def pos(self, body):
        return self.positions[body].copy()

    def tilt_deg(self, body):
        return self.tilts[body]

    def speed(self, body):
        return self.speeds[body]

    def flask_lip(self):
        return self.lip.copy()

    def touching(self, kind_a, kind_b):
        return sum(total for (a, b), (_, total) in self.contacts.items() if {a[0], b[0]} == {kind_a, kind_b})


def run(bench, monitor, seconds):
    for _ in range(round(seconds / DT)):
        bench.time += DT
        monitor.update()


@pytest.fixture
def bench():
    return Bench()


@pytest.fixture
def monitor(bench):
    return RuleMonitor(RuleSpec(), bench)


def broken(monitor):
    return monitor.report()["broken"]


def test_every_rule_has_a_text_and_a_label_with_its_number():
    spec = RuleSpec(max_open_s=7.0, flame_radius_m=0.12)
    texts, labels = spec.texts(), spec.labels()
    assert set(texts) == set(labels) == {rule for rule, _, _ in RULES}
    assert "7 s" in texts["open_time"] and "12 cm" in texts["dish_near_flame"] and "12 cm" in labels["pour_near_flame"]
    assert len(RULES) == 14


def test_a_closed_filled_plate_passes(bench, monitor):
    run(bench, monitor, 1.0)
    report = monitor.report()
    assert report["passed"] and report["broken"] == []
    assert [rule["rule"] for rule in report["rules"]] == [rule for rule, _, _ in RULES]


def test_open_time_adds_up_across_openings(bench, monitor):
    bench.lid_seated = False
    run(bench, monitor, 3.0)
    bench.lid_seated = True
    run(bench, monitor, 10.0)  # closed time does not count
    assert "open_time" not in monitor.violations
    bench.lid_seated = False
    run(bench, monitor, 1.9)
    assert "open_time" not in monitor.violations  # 4.9 s in total
    run(bench, monitor, 0.2)
    assert monitor.violations["open_time"]["t"] == pytest.approx(15.0, abs=0.1)
    assert monitor.open_s == pytest.approx(5.1, abs=0.03)


def test_the_open_dish_must_stay_by_the_flame(bench, monitor):
    bench.positions[BASE] = np.array([0.26 + 0.11, 0.0, 0.0])
    run(bench, monitor, 0.5)  # far from the flame but closed: fine
    assert "dish_near_flame" not in monitor.violations
    bench.lid_seated = False
    run(bench, monitor, 0.1)
    assert "dish_near_flame" in monitor.violations and "11 cm" in monitor.violations["dish_near_flame"]["detail"]


def test_pouring_away_from_the_flame(bench, monitor):
    bench.lip = np.array([0.26, 0.105, 0.10])
    run(bench, monitor, 0.5)  # flask is there but nothing flows
    assert "pour_near_flame" not in monitor.violations
    bench.flow_ml_s = 8.0
    run(bench, monitor, 0.1)
    assert "pour_near_flame" in monitor.violations


def test_lid_put_down_or_turned_over(bench, monitor):
    bench.lid_seated = False
    bench.tilts[LID] = 30.0
    run(bench, monitor, 0.2)
    assert not monitor.violations
    bench.tilts[LID] = 50.0
    run(bench, monitor, 0.1)
    assert "lid_faces_down" in monitor.violations
    bench.contacts = {(("lid",), ("world",)): (0.2, 0.3)}
    run(bench, monitor, 0.1)
    assert monitor.violations["lid_never_down"]["detail"] == "the lid was put down on the bench"


def test_a_seated_lid_may_rest_on_the_dish(bench, monitor):
    bench.contacts = {(("base",), ("lid",)): (0.1, 0.2), (("base",), ("world",)): (0.2, 0.4)}
    run(bench, monitor, 1.0)
    assert not monitor.violations


def test_flask_touching_the_dish(bench, monitor):
    bench.contacts = {(("flask",), ("lid",)): (0.02, 0.03)}  # lighter than a touch
    run(bench, monitor, 0.1)
    assert "no_touch" not in monitor.violations
    bench.contacts = {(("base",), ("flask",)): (0.5, 0.9)}
    run(bench, monitor, 0.1)
    assert monitor.violations["no_touch"]["detail"] == "the flask touched the dish base"


def test_breaking_things(bench, monitor):
    bench.contacts = {(("flask",), ("robot", "pour", True)): (60.0, 120.0)}  # a firm grip on the neck: two fingers at 60 N
    run(bench, monitor, 0.1)
    assert "intact" not in monitor.violations
    bench.contacts = {(("flask",), ("world",)): (160.0, 160.0)}
    run(bench, monitor, 0.1)
    assert "broke" in monitor.violations["intact"]["detail"]


def test_arms_must_not_hit_the_bench_the_lamp_or_each_other(bench):
    for pair, words in (
        ((("robot", "pour", False), ("world",)), "the pour arm hit the bench"),
        ((("lamp",), ("robot", "lid", True)), "the lid arm hit the lamp"),
        ((("robot", "lid", False), ("robot", "pour", False)), "the two arms hit each other"),
        ((("flask",), ("robot", "lid", False)), "the lid arm knocked the flask with something other than its fingers"),
        ((("base",), ("robot", "pour", False)), "the pour arm knocked the dish with something other than its fingers"),
    ):
        monitor = RuleMonitor(RuleSpec(), bench)
        bench.contacts = {pair: (1.0, 1.5)}  # a brush lighter than the limit
        run(bench, monitor, 0.1)
        assert "no_collision" not in monitor.violations
        bench.contacts = {pair: (30.0, 40.0)}
        run(bench, monitor, 0.1)
        assert monitor.violations["no_collision"]["detail"] == f"{words} (40 N)"
    bench.contacts = {}


def test_holding_the_flask_and_the_lid_is_not_a_collision(bench, monitor):
    bench.lid_seated = False
    bench.contacts = {(("flask",), ("robot", "pour", True)): (40.0, 80.0), (("lid",), ("robot", "lid", True)): (3.0, 6.0)}
    run(bench, monitor, 1.0)
    assert not monitor.violations


def test_crushing_the_lid_counts_the_whole_grip(bench):
    monitor = RuleMonitor(RuleSpec(), bench)
    bench.contacts = {(("lid",), ("robot", "lid", True)): (4.0, 16.0)}  # four pads at 4 N each
    run(bench, monitor, 0.1)
    assert "cracked" in monitor.violations["intact"]["detail"]


@pytest.mark.parametrize(
    "change, rule",
    [
        (lambda b: setattr(b, "dish_ml", 14.0), "fill"),
        (lambda b: setattr(b, "dish_ml", 26.0), "fill"),
        (lambda b: setattr(b.liquid, "coverage", np.array([[0.9]])), "coverage"),
        (lambda b: setattr(b, "spilled_ml", 3.5), "spill"),
        (lambda b: setattr(b.liquid, "mean_pour_temperature", np.array([[43.0]])), "pour_temperature"),
        (lambda b: setattr(b.liquid, "mean_pour_temperature", np.array([[65.0]])), "pour_temperature"),
        (lambda b: setattr(b, "lid_seated", False), "closed"),
        (lambda b: b.speeds.__setitem__(BASE, 0.05), "closed"),
        (lambda b: setattr(b, "contacts", {(("lid",), ("robot", "lid", True)): (1.0, 2.0)}), "closed"),
        (lambda b: b.tilts.__setitem__(FLASK, 20.0), "flask_returned"),
        (lambda b: b.positions.__setitem__(FLASK, np.array([0.5, 0.0, 0.1])), "flask_returned"),
        (lambda b: setattr(b, "contacts", {(("flask",), ("robot", "pour", True)): (20.0, 40.0)}), "flask_returned"),
    ],
)
def test_rules_judged_at_the_end(bench, monitor, change, rule):
    change(bench)
    assert broken(monitor) == [rule]


def test_changing_a_number_changes_the_rule(bench):
    monitor = RuleMonitor(RuleSpec(max_open_s=2.0, fill_window_ml=(18.0, 19.0)), bench)
    bench.lid_seated = False
    run(bench, monitor, 2.1)
    bench.lid_seated = True
    assert broken(monitor) == ["open_time", "fill"]


def test_a_rule_keeps_the_first_moment_it_broke(bench, monitor):
    bench.contacts = {(("base",), ("flask",)): (1.0, 1.0)}
    run(bench, monitor, 0.5)
    first = monitor.violations["no_touch"]["t"]
    run(bench, monitor, 2.0)
    assert monitor.violations["no_touch"]["t"] == first == pytest.approx(0.02)
