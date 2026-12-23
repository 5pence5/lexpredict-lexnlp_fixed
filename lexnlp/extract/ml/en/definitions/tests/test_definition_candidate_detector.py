"""The bundled model of defined terms."""

import pytest

from lexnlp.extract.ml.en.definitions.definition_candidate_detector import DefinitionCandidateDetector
from lexnlp.extract.ml.en.definitions.definition_candidates import find_candidates, get_features

TEXT = (
    "This Agreement is made by Acme Widgets, Inc. (the “Company”). “Net Sales” means all amounts invoiced. "
    "The goods are sold “as is”."
)


@pytest.fixture(scope="module")
def detector():
    loaded = DefinitionCandidateDetector()
    loaded.load_compressed()
    return loaded


def test_candidates_include_what_is_no_term():
    assert [TEXT[slice(*c.span)] for c in find_candidates(TEXT)] == ["Company", "Net Sales", "as is"]


def test_features_do_not_reveal_what_the_rules_say():
    features = get_features(TEXT, find_candidates(TEXT)[1])
    assert features["after_2"] == "means"
    assert "rules" not in features


def test_finds_terms_with_exact_edges(detector):
    spans = detector.find_definition_spans(TEXT)
    assert [TEXT[slice(*span.term_span)] for span in spans] == ["Company", "Net Sales"]
    assert TEXT[slice(*spans[1].meaning_span)] == "all amounts invoiced"


def test_long_text(detector):
    # the layered model failed on any text over 127 words
    spans = detector.find_definition_spans("The parties agree as follows. " * 200 + TEXT)
    assert [span.term for span in spans] == ["Company", "Net Sales"]


def test_threshold(detector):
    strict = DefinitionCandidateDetector(threshold=1.01)
    strict.load_compressed()
    assert strict.find_definition_spans(TEXT) == []
    assert len(detector.score(TEXT)) == 3


def test_empty_text(detector):
    assert detector.find_definition_spans("") == []


def test_unloaded_model():
    with pytest.raises(RuntimeError, match="Load or train"):
        DefinitionCandidateDetector().score(TEXT)


def test_train_save_and_load(tmp_path):
    candidates = find_candidates(TEXT)
    rows = [(get_features(TEXT, c), c.source == "quoted" and TEXT[c.span[0]].isupper()) for c in candidates] * 5
    trained = DefinitionCandidateDetector()
    trained.train(rows, weights=[1.0] * len(rows))
    path = trained.save(tmp_path / "model.json")
    loaded = DefinitionCandidateDetector()
    loaded.load_compressed(path)
    assert loaded.score(TEXT) == trained.score(TEXT)
    assert [span.term for span in loaded.find_definition_spans(TEXT)] == ["Company", "Net Sales"]


@pytest.mark.parametrize("content", [b"{}", b"PK\x03\x04\xff\xfe", b"[]"])
def test_other_files_are_refused(tmp_path, content):
    path = tmp_path / "other"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="not a definition candidate model"):
        DefinitionCandidateDetector().load_compressed(path)
