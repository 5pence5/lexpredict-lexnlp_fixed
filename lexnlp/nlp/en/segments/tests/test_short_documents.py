"""The bundled segmenters must always receive the width they were trained on."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import numpy
import pytest

from lexnlp.nlp.en.segments import pages, paragraphs, sections, titles
from lexnlp.nlp.en.segments.utils import (
    build_document_distribution,
    build_document_line_distribution,
    feature_lines_count,
)

LINES = ["SECTION 1. Term", "The term is one year.", "", "SECTION 2. Rent", "Rent is due monthly.", "Signed."]


class _RecordingModel:
    def __init__(self) -> None:
        self.widths: list[int] = []

    def predict_proba(self, features: numpy.ndarray) -> numpy.ndarray:
        features = numpy.asarray(features)
        self.widths.append(features.shape[1])
        return numpy.tile([1.0, 0.0], (len(features), 1))


@pytest.mark.parametrize(
    ("owner", "model_name", "function"),
    [
        (sections.SectionSegmenterModel, "SECTION_SEGMENTER_MODEL", sections.get_sections),
        (pages, "PAGE_SEGMENTER_MODEL", pages.get_model_pages),
        (titles, "SECTION_SEGMENTER_MODEL", titles.get_titles),
    ],
    ids=["sections", "pages", "titles"],
)
def test_width_does_not_depend_on_length(monkeypatch: pytest.MonkeyPatch, owner, model_name: str, function) -> None:
    model = _RecordingModel()
    monkeypatch.setattr(owner, model_name, model)
    for count in range(1, len(LINES) + 1):
        list(function("\n".join(LINES[:count])))
    assert len(model.widths) == len(LINES)
    assert len(set(model.widths)) == 1


@pytest.mark.parametrize("function", [sections.get_sections, pages.get_pages, pages.get_model_pages])
def test_empty_text(function) -> None:
    assert list(function("")) == []


@pytest.mark.parametrize("function", [sections.get_sections, pages.get_pages, pages.get_model_pages, titles.get_titles])
def test_text_without_latin_characters(function) -> None:
    list(function("договор\nаренды\nпомещения"))


def test_distributions_without_known_characters() -> None:
    assert set(build_document_distribution("договор").values()) == {0.0}
    line_distribution = build_document_line_distribution("договор")
    assert {value for key, value in line_distribution.items() if key.startswith("doc_char")} == {0.0}


def test_feature_lines_count() -> None:
    assert [feature_lines_count(n, 3, 3) for n in (1, 3, 4, 9)] == [4, 4, 4, 9]
    assert feature_lines_count(1, 1, 5) == 6


@pytest.mark.parametrize("names", [sections.get_section_feature_names, paragraphs.get_paragraph_break_feature_names])
def test_feature_names_follow_the_line_count(names) -> None:
    assert len(names(1, 3, 3)) < len(names(4, 3, 3))
