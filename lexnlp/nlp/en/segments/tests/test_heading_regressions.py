"""Regression tests for missed and false headings and for texts with Windows line endings."""

import pytest

from lexnlp.nlp.en.segments.hierarchy import SegmentKind, segment_document
from lexnlp.nlp.en.segments.pages import get_pages
from lexnlp.nlp.en.segments.sections import get_section_spans, get_sections_re
from lexnlp.nlp.en.segments.titles import get_titles

CONTRACT = "".join(
    f"Section {number}. Heading {number}.\n\nThe parties agree on the matter number {number} as set out here.\n\n"
    for number in range(1, 9)
)


def get_headings(text: str) -> list[str]:
    hierarchy = segment_document(
        text,
        paragraph_segmenter=lambda part: [(0, len(part))],
        paragraph_backend_id="tests.whole",
        sentence_segmenter=lambda part: [(0, len(part))],
        sentence_backend_id="tests.whole",
    )
    return [segment.label for segment in hierarchy.segments(SegmentKind.SECTION)]


@pytest.mark.parametrize(
    "heading",
    [
        "SECTION 1. SHORT TITLE",
        "Section 2.01. Definitions. The following terms have these meanings.",
        "ARTICLE I. DEFINITIONS",
        "ARTICLE ONE",
        "SEC. 2. TERM",
        "ANNEX A",
        "SCHEDULE OF FEES",
        "Section 3(b)(ii) Notice",
        "TITLE 11—BANKRUPTCY",
    ],
)
def test_heading_is_found(heading):
    assert get_headings(f"Some text here.\n\n{heading}\n\nBody of it.\n") == [heading]


@pytest.mark.parametrize(
    "text",
    [
        "Section 5.1 of this Agreement shall survive termination.",
        "Section 5.1 (a) shall survive termination.",
        "Title to the Goods shall pass on delivery.",
        "Part of the Premises is let.",
        "in accordance with\nSection 5.1.\n",
        "SEC filings of the Company are public.",
    ],
)
def test_sentence_is_not_a_heading(text):
    assert get_headings(f"Some text here.\n\n{text}\n") == []


@pytest.mark.parametrize("use_ml", [True, False])
def test_windows_line_endings_give_the_same_sections(use_ml):
    windows_text = CONTRACT.replace("\n", "\r\n")
    expected = list(get_section_spans(CONTRACT, use_ml=use_ml))
    actual = list(get_section_spans(windows_text, use_ml=use_ml))
    assert len(expected) > 5
    assert [section.title for section in actual] == [section.title for section in expected]
    assert [section.text.replace("\r\n", "\n") for section in actual] == [section.text for section in expected]
    assert all(windows_text[section.start : section.end] == section.text for section in actual)


def test_text_before_the_second_section_is_kept_when_the_first_starts_the_text():
    text = "\n1. First\n\n2. Second\n\n3. Third\n"
    assert "".join(get_sections_re(text)) == text


def test_article_ranks_above_section_and_levels_stay_positive():
    text = "x\n\nSECTION 1.1 Foo.\n\nARTICLE I Bar.\n\nPART A Baz.\n\nARTICLE II Bar.\n"
    levels = {s.title: (s.level, s.abs_level) for s in get_section_spans(text, use_ml=False) if s.title}
    assert levels["ARTICLE II"][1] < levels["SECTION 1.1"][1]
    assert min(level for level, _ in levels.values()) >= 1


def test_bullet_of_a_private_font_does_not_hide_titles():
    text = "\n\nEMPLOYMENT AGREEMENT\n\nThis agreement is made by the parties named below.\n"
    titles = list(get_titles(text))
    assert titles
    assert list(get_titles(text + "\uf0b7 a bullet\n", safe_failure=False)) == titles


def test_text_without_page_breaks_is_one_page():
    text = "one\ntwo\nthree\nfour\nfive"
    assert list(get_pages(text)) == [text]
