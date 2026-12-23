"""Layout rules of the sentence splitter, and the text shapes which used to break it."""

import time
from concurrent.futures import ThreadPoolExecutor

import nupunkt
import pytest

from lexnlp.nlp.en.segments.sentences import (
    get_punkt_sentence_span,
    get_sentence_list,
    get_sentence_span,
    get_sentence_span_list,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Clause numbers stay with what they introduce
        ("8. Insurance. The Tenant shall insure.", ["8. Insurance.", "The Tenant shall insure."]),
        ("It ends. 4.4. Our Review. We may review.", ["It ends.", "4.4. Our Review.", "We may review."]),
        ("SECTION 3. Rent\n\nRent is due.", ["SECTION 3. Rent", "Rent is due."]),
        ("6.\n\nSOURCE CODE", ["6.", "SOURCE CODE"]),
        # Abbreviations
        ("It was dated Jan. 5, 2010. It ended.", ["It was dated Jan. 5, 2010.", "It ended."]),
        ("See 123 F.3d 456 (9th Cir. 2001). It held so.", ["See 123 F.3d 456 (9th Cir. 2001).", "It held so."]),
        ("Any non-U.S. Subsidiary may pay. It may not.", ["Any non-U.S. Subsidiary may pay.", "It may not."]),
        ("Notify KI, Inc. in writing. Then wait.", ["Notify KI, Inc. in writing.", "Then wait."]),
        # A letter after "Exhibit" is not an initial, except in a heading
        ("It is in Exhibit A. The Company pays.", ["It is in Exhibit A.", "The Company pays."]),
        ("Exhibit A. The Premises", ["Exhibit A. The Premises"]),
        ("Robert A. Jones agrees. He pays.", ["Robert A. Jones agrees.", "He pays."]),
        # Names which start in lower case do start a sentence
        ("Rent is due. iMedicor pays it.", ["Rent is due.", "iMedicor pays it."]),
        # Page breaks and hard wrapping
        ("as set forth below, you\n\n\nwill be eligible.", ["as set forth below, you\n\n\nwill be eligible."]),
        ("The Company maintains a Benefits\nPlan. It pays.", ["The Company maintains a Benefits\nPlan.", "It pays."]),
        # Short but complete sentences are kept, OCR artifacts are not
        ("Do you agree? I do. It is so.", ["Do you agree?", "I do.", "It is so."]),
        ("The end.\n\n~~ ``\n\nba af", ["The end."]),
        # Contents and tables
        (
            "Contents\nRent ........ 5\nTerm ........ 6",
            ["Contents", "Rent ........ 5", "Term ........ 6"],
        ),
        ("", []),
        (" \n \n", []),
    ],
)
def test_sentences(text: str, expected: list[str]) -> None:
    assert get_sentence_list(text) == expected


@pytest.mark.parametrize("line_end", ["\r\n", "\r"])
def test_line_ends_do_not_change_the_sentences(line_end: str) -> None:
    text = "ARTICLE I\n\nThe Lessee pays rent\neach month. It is due.\n\n2. Term. One year."
    expected = [sentence.split() for sentence in get_sentence_list(text)]
    other = text.replace("\n", line_end)
    spans = get_sentence_span_list(other)
    assert [sentence.split() for _, _, sentence in spans] == expected
    assert all(other[start:end] == sentence for start, end, sentence in spans)


@pytest.mark.parametrize(
    "text",
    [
        "Fee table\n" + "ab      " * 20_000,
        "x" + " " * 200_000 + "y",
        "x" + "\n " * 100_000 + "y",
        "Fee\n" + "a . . . . . " * 10_000,
        "U.S. " * 20_000,
        "1. " * 20_000,
    ],
    ids=["gaps", "spaces", "blank lines", "dot leaders", "abbreviations", "numbers"],
)
def test_time_is_linear(text: str) -> None:
    started = time.perf_counter()
    get_sentence_list(text)
    # The quadratic versions of these took minutes
    assert time.perf_counter() - started < 5


def test_changes_to_the_shared_nupunkt_model_have_no_effect() -> None:
    text = "They sold the widget. The buyer paid."
    shared = nupunkt.load("default")
    expected = get_sentence_list(text)
    shared.add_abbreviation("widget")
    try:
        assert get_sentence_list(text) == expected
    finally:
        shared.remove_abbreviation("widget")


def test_threads_agree() -> None:
    texts = [f"{i}. Term. The lease of Acme Inc. ends on Jan. {i}, 2010. It is final.\n\nNext {i}." for i in range(200)]
    expected = [get_sentence_list(text) for text in texts]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(get_sentence_list, texts)) == expected


def test_earlier_splitter_is_still_available() -> None:
    text = "It was agreed. 8. Insurance. The Tenant shall insure."
    assert [s for _, _, s in get_punkt_sentence_span(text)][1] == "8."
    assert [s for _, _, s in get_sentence_span(text)][1] == "8. Insurance."
