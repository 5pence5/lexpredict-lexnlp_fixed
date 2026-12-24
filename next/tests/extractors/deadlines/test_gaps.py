"""Long blank gaps, as text from PDF files has them."""

from __future__ import annotations

from decimal import Decimal

import pytest

import lexnext
from lexnext.core.values import DateValue, DurationValue
from lexnext.extractors.deadlines.gaps import shorten
from lexnext.extractors.deadlines.scan import scan
from lexnext.extractors.deadlines.timeline import timeline
from tests.clock import least_seconds


@pytest.mark.parametrize("gap", [" ", "\n", "\t", "\r\n", " \n", "\xa0"])
@pytest.mark.parametrize(
    "words",
    ["Payment is due within 30 days", "six (6) to nine (9) months", "by the end of", "1 May"],
)
def test_long_gaps_are_read_quickly(words: str, gap: str) -> None:
    text = words + gap * 20_000 + "x"
    only = ["deadlines.time"]
    lexnext.extract("x", locale="en", extractors=only)  # loading plug-ins is not timed

    def read() -> None:
        lexnext.extract(text, locale="en", extractors=only)
        timeline(text)

    assert least_seconds(read, 2) < 2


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


@pytest.mark.parametrize(
    "text",
    [
        "Pay within thirty                   (30) days after the Closing.",
        "Pay within thirty (30)          days after the Closing.",
        "Pay within thirty\n\n\n\n\n          (30) days after the Closing.",
    ],
)
def test_wide_layout_gaps_do_not_split_an_amount(text: str) -> None:
    (item,) = lexnext.extract(text, locale="en", kinds={"duration"}).extractions
    assert item.value == DurationValue(Decimal(30), "day")
    assert text[item.start : item.end].endswith("days")
    assert len(lexnext.extract(text, locale="en", kinds={"deadline"}).extractions) == 1


@pytest.mark.parametrize(
    "text", ["the Regulations 2010 Business Day means", "1\n\n\n\nbusiness day"]
)
def test_years_and_page_numbers_are_no_amounts(text: str) -> None:
    assert not lexnext.extract(text, locale="en", kinds={"duration"}).extractions


def test_a_blank_amount_keeps_its_unit() -> None:
    (item,) = lexnext.extract("within [***] days", locale="en", kinds={"duration"}).extractions
    assert item.value is None
    assert dict(item.attributes)["unit"] == "day"
