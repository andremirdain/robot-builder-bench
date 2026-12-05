"""The showcase designs in examples/showcase assemble with the current kit and start without trouble."""

import json
from pathlib import Path

import pytest

from robot_builder.design import load_design
from robot_builder.episode import Episode
from robot_builder.tasks import get_task

SHOWCASE = sorted((Path(__file__).resolve().parents[1] / "examples" / "showcase").glob("*.json"))


def test_there_are_showcase_designs():
    assert len(SHOWCASE) >= 8


@pytest.mark.parametrize("path", SHOWCASE, ids=lambda p: p.stem)
def test_showcase_design_assembles_and_starts_clean(path):
    design, issues = load_design(json.loads(path.read_text()))
    assert design is not None and not issues, issues
    episode = Episode(get_task("t1_reach"), design, 0)
    assert not episode.start_issues(), episode.start_issues()
    assert design.cost > 0 and design.mass > 0
