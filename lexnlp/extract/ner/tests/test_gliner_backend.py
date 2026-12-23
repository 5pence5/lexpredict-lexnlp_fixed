"""The optional GLiNER backend. The model itself is replaced, so these tests need neither the extra nor a download."""

from unittest.mock import patch

import pytest

from lexnlp.extract.ner import gliner_backend
from lexnlp.extract.ner.gliner_backend import extract_gliner_entities, extract_names, gliner_is_available

TEXT = (
    'This Agreement is between Acme Holdings, Inc. ("Seller"), Johns Hopkins University (the "Research Center") and '
    'Jane Q. Smith ("Buyer"). The Research Center pays Seller.'
)


class FakeModel:
    def __init__(self, *found: tuple[str, str, float]) -> None:
        self.found = found

    def extract_entities_long(self, text, labels, **options):
        assert options["include_spans"] and options["include_confidence"]
        entities = {label: [] for label in labels}
        for label, name, confidence in self.found:
            start = text.rindex(name)
            entities[label].append({"text": name, "start": start, "end": start + len(name), "confidence": confidence})
        return {"entities": entities}


@pytest.fixture
def model():
    fake = FakeModel(
        ("company", "Acme Holdings, Inc", 0.99),
        ("company", "Johns Hopkins University", 0.95),
        ("company", "Research Center", 0.9),
        ("person", "Jane Q. Smith", 0.97),
        ("person", "Q. Smith", 0.85),
        ("person", "Seller", 0.96),
        ("company", "This Agreement", 0.6),
        ("contract role", "Buyer", 0.99),
    )
    with patch.object(gliner_backend, "_load_model", return_value=fake) as load:
        yield load


def test_entities_have_exact_positions_and_scores(model):
    matches = extract_gliner_entities(TEXT)
    assert all(TEXT[match.start : match.end] == match.text for match in matches)
    assert [(match.text, match.label) for match in matches] == [
        ("Acme Holdings, Inc", "ORG"),
        ("Johns Hopkins University", "ORG"),
        ("Jane Q. Smith", "PERSON"),
        ("Research Center", "ORG"),
        ("Seller", "PERSON"),
    ]
    assert {match.backend for match in matches} == {"gliner"}
    assert matches[0].score == pytest.approx(0.99)


def test_threshold(model):
    assert [match.text for match in extract_gliner_entities(TEXT, threshold=0.98)] == ["Acme Holdings, Inc"]
    assert "This Agreement" in [match.text for match in extract_gliner_entities(TEXT, threshold=0.55)]


def test_names_join_rules_and_model(model):
    names = extract_names(TEXT)
    assert [(name.text, name.label, name.backend) for name in names] == [
        ("Acme Holdings, Inc.", "ORG", "rules"),
        ("Johns Hopkins University", "ORG", "gliner"),
        ("Jane Q. Smith", "PERSON", "gliner"),
    ]


def test_model_name(model, monkeypatch):
    extract_gliner_entities(TEXT)
    model.assert_called_with(gliner_backend.DEFAULT_MODEL)
    monkeypatch.setenv("LEXNLP_GLINER_MODEL", "/models/tuned")
    extract_gliner_entities(TEXT)
    model.assert_called_with("/models/tuned")
    extract_gliner_entities(TEXT, model_name="other")
    model.assert_called_with("other")


def test_empty_and_wrong_input(model):
    assert extract_gliner_entities(" \n") == []
    with pytest.raises(TypeError, match="text must be str"):
        extract_gliner_entities(None)
    model.assert_not_called()


def test_missing_extra():
    gliner_backend._load_model.cache_clear()
    with patch.dict("sys.modules", {"gliner2": None}):
        assert gliner_is_available() is False
        with pytest.raises(ImportError, match=r"lexnlp\[gliner\]"):
            extract_gliner_entities(TEXT)
