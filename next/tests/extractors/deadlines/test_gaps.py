"""Long blank gaps, as text from PDF files has them."""

from __future__ import annotations

import time

import pytest

import lexnext
from lexnext.core.values import DateValue
from lexnext.extractors.deadlines.gaps import shorten
from lexnext.extractors.deadlines.scan import scan
from lexnext.extractors.deadlines.timeline import timeline


@pytest.mark.parametrize("gap", [" ", "\n", "\t", "\r\n", " \n", "\xa0"])
@pytest.mark.parametrize(
    "words",
    ["Payment is due within 30 days", "six (6) to nine (9) months", "by the end of", "1 May"],
)
def test_long_gaps_are_read_quickly(words: str, gap: str) -> None:
    text = words + gap * 20_000 + "x"
    begin = time.perf_counter()
    lexnext.extract(text, locale="en")
    timeline(text)
    assert time.perf_counter() - begin < 2


@pytest.mark.parametrize("gap", [" " * 500, "\n" * 40, "\n \t" * 90])
def test_positions_are_those_of_the_whole_text(gap: str) -> None:
    text = f"{gap}Buyer{gap}shall pay within 30 days after 1 June{gap}2026.{gap}The end"
    (item,) = lexnext.extract(text, locale="en", kinds={"deadline"}).extractions
    assert text[item.start : item.end].startswith("30 days after 1 June")
    (trigger,) = item.parts_of("trigger")
    assert text[trigger.start : trigger.end].startswith("1 June")
    (entry,) = timeline(text)
    assert entry.start == text.index("30 days")
    assert text[entry.start : entry.end].startswith("30 days after 1 June")


def test_shorten_maps_every_position_back() -> None:
    text = "a" + " " * 50 + "b" + "\n" * 50 + "c" + " " * 5 + "d" + " " * 40
    short = shorten(text)
    assert len(short.text) < 60
    for position, character in enumerate(short.text):
        if not character.isspace():
            assert text[short.start(position)] == character
            assert short.end(position + 1) == short.start(position) + 1
    assert shorten("no long gap").text == "no long gap"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1\n\nMay 3, 2016", DateValue(2016, 5, 3)),
        ("12\nMay 3, 2016", DateValue(2016, 5, 3)),
        ("Page 2\n\nMarch 2016", DateValue(2016, 3)),
        ("3 May\n2016", DateValue(2016, 5, 3)),
        ("3\nMay 2016", DateValue(2016, 5, 3)),
    ],
)
def test_a_page_number_is_no_day(text: str, expected: DateValue) -> None:
    (mention,) = scan(text).dates
    assert mention.value == expected
