"""Guards the extraction quality on the tuning half of the labelled contract passages."""

from __future__ import annotations

import json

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


FLOORS_BY_LANGUAGE = {
    "de": {"definition": 0.88, "condition": 0.89, "constraint": 0.90},
    "es": {"definition": 0.87, "condition": 0.94, "constraint": 0.87},
    "pt": {"definition": 0.90, "condition": 0.90, "constraint": 0.93},
}


@pytest.mark.parametrize("language", FLOORS_BY_LANGUAGE)
def test_quality_does_not_drop_in_other_languages(language):
    scores = score("dev", language=language)
    for kind, floor in FLOORS_BY_LANGUAGE[language].items():
        assert scores[kind].f1 >= floor, scores[kind].mistakes


def test_labels_of_another_language_come_from_a_folder(tmp_path):
    text = "Wenn der Mieter nicht zahlt, kann der Vermieter kündigen."
    row = {
        "text": text,
        "split": "dev",
        "types": ["condition"],
        "spans": [{"type": "condition", "start": 0, "end": 4, "quote": "Wenn"}],
    }
    (tmp_path / "clauses").mkdir()
    (tmp_path / "clauses/german.jsonl").write_text(json.dumps(row), encoding="utf-8")
    found = score("dev", language="de", labels=tmp_path)["condition"]
    assert (found.found, found.matched) == (1, 1)
