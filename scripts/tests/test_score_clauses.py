"""Guards the extraction quality on the tuning half of the labelled contract passages."""

from __future__ import annotations

import pytest

from scripts.score_clauses import score

# a little under the scores at the time of writing: raise them when extraction improves
FLOORS = {
    # (F1, word overlap of the meaning, clause or limit)
    "definition": (0.96, 0.88),
    "condition": (0.95, 0.90),
    "constraint": (0.93, 0.93),
}


@pytest.fixture(scope="module")
def scores():
    return score("dev")


@pytest.mark.parametrize("kind", FLOORS)
def test_quality_does_not_drop(scores, kind):
    f1, part_f1 = FLOORS[kind]
    assert scores[kind].f1 >= f1, scores[kind].mistakes
    assert scores[kind].part_f1 >= part_f1, scores[kind].mistakes


def test_model_is_as_good_as_the_rules():
    assert score("dev", use_model=True)["definition"].f1 >= 0.96
