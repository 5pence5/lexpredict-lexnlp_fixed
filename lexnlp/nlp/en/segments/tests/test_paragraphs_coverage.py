"""Coverage tests for :mod:`lexnlp.nlp.en.segments.paragraphs` missing lines."""

import time

import pytest

import lexnlp.nlp.en.segments.paragraphs as paragraphs
from lexnlp.nlp.en.segments.paragraphs import (
    get_model_paragraph_spans,
    get_paragraph_list,
    get_paragraph_spans,
    splitlines_with_spans,
)


def test_splitlines_with_spans_none_returns_empty() -> None:
    lines, spans = splitlines_with_spans(None)  # type: ignore[arg-type]
    assert lines == []
    assert spans == []


def test_splitlines_with_spans_pins_offsets() -> None:
    lines, spans = splitlines_with_spans("ab\ncd")
    assert lines == ["ab", "cd"]
    assert spans == [(0, 3), (3, 5)]


def test_empty_text_has_no_paragraphs() -> None:
    assert list(get_paragraph_spans("")) == []


class _UnusableModel:
    def predict_proba(self, features):  # noqa: ANN001, ANN202
        raise AssertionError("the model must not be asked")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Only one line.", ["Only one line."]),
        ("One line.\nAnother line.", ["One line.\nAnother line."]),
        ("First.\n\nSecond.", ["First.\n\n", "Second."]),
        ("\n\nAfter blank lines.", ["\n\nAfter blank lines."]),
        ("Договор аренды", ["Договор аренды"]),
        ("\n", []),
    ],
)
def test_texts_shorter_than_the_window_never_reach_the_model(
    monkeypatch: pytest.MonkeyPatch, text: str, expected: list[str]
) -> None:
    monkeypatch.setattr(paragraphs, "PARAGRAPH_SEGMENTER_MODEL", _UnusableModel())
    assert [paragraph for _, _, paragraph in get_model_paragraph_spans(text)] == expected


class _FeatureMismatchModel:
    def predict_proba(self, features):  # noqa: ANN001, ANN202
        raise ValueError("Number of features of the model must match the input. Model n_features is 361.")


def test_feature_mismatch_falls_back_to_whole_text(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "First paragraph line one.\nSecond line here.\n\nSecond paragraph here.\n"
    monkeypatch.setattr(paragraphs, "PARAGRAPH_SEGMENTER_MODEL", _FeatureMismatchModel())
    assert list(get_model_paragraph_spans(text)) == [(0, len(text), text)]


class _OtherErrorModel:
    def predict_proba(self, features):  # noqa: ANN001, ANN202
        raise ValueError("some unrelated model failure")


def test_other_value_error_reraises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paragraphs, "PARAGRAPH_SEGMENTER_MODEL", _OtherErrorModel())
    with pytest.raises(ValueError, match="unrelated model failure"):
        list(get_model_paragraph_spans("Some text here.\n" * 5))


def test_text_without_predicted_breaks_is_one_paragraph(monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoBreaks:
        def predict_proba(self, features):  # noqa: ANN001, ANN202
            return [[1.0, 0.0]] * len(features)

    monkeypatch.setattr(paragraphs, "PARAGRAPH_SEGMENTER_MODEL", _NoBreaks())
    text = "Some text here.\n" * 5
    assert list(get_model_paragraph_spans(text)) == [(0, len(text), text)]


MARGIN = (
    "This is the first line of a paragraph which is wrapped at a margin near sixty\n"
    "characters, so that its lines all end about there and none of them ends early.\n"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Blank lines
        ("One.\n\nTwo.\n\n\nThree.\n\nFour.\n\nFive.", ["One.", "Two.", "Three.", "Four.", "Five."]),
        # A number on a line of its own goes with its text, but not with the next number
        ("1.\n\nThe rent is due.\n\n2.\n\n3.\n\nThe term ends.", ["1. The rent is due.", "2.", "3. The term ends."]),
        # A sentence goes on over a page break; page numbers between paragraphs stand alone
        (
            "The tenant shall pay the\n\n7\n\nrent.\n\n8\n\nThe end.",
            ["The tenant shall pay the 7 rent.", "8", "The end."],
        ),
        # No blank lines: indents, numbers and short lines
        (f"     {MARGIN}     {MARGIN}", [MARGIN, MARGIN]),
        (f"(a) {MARGIN}(b) {MARGIN}", [f"(a) {MARGIN}", f"(b) {MARGIN}"]),
        (f"TERM\n{MARGIN}It ends.\nRENT\n{MARGIN}", ["TERM", f"{MARGIN}It ends.", "RENT", MARGIN]),
        # Every line is a paragraph
        ("\n".join(["Word " * 60 + "end.", "Short.", "Word " * 50 + "end."]), None),
    ],
)
@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_layout(text: str, expected: list[str] | None, line_end: str) -> None:
    expected = text.split("\n") if expected is None else expected
    text = text.replace("\n", line_end)
    assert [" ".join(p.split()) for p in get_paragraph_list(text)] == [" ".join(p.split()) for p in expected]
    spans = list(get_paragraph_spans(text))
    assert "".join(paragraph for _, _, paragraph in spans) == text
    assert all(text[start:end] == paragraph for start, end, paragraph in spans)


def test_settings_of_the_model_select_the_model() -> None:
    text = "One.\n\nTwo.\n\nThree.\n\nFour.\n\nFive."
    assert list(get_paragraph_spans(text, window_pre=3)) == list(get_model_paragraph_spans(text))


@pytest.mark.parametrize("unit", ["word ", " ", "- ", "7 ", "\n", "(a)\n", "1.\n\n"])
def test_time_is_linear(unit: str) -> None:
    text = unit * (60_000 // len(unit)) + "x"
    start = time.perf_counter()
    assert "".join(get_paragraph_list(text)) == text
    assert "".join(get_paragraph_list(f"- {text}\nend")) == f"- {text}\nend"
    assert time.perf_counter() - start < 5
