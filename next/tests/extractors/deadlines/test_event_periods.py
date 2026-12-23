"""Times without an amount, blanks and lists of periods. The texts here are invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

import lexnext
from lexnext.core.values import DateValue
from lexnext.extractors.deadlines.plugin import DeadlineRule, EventPeriod
from lexnext.extractors.deadlines.scan import scan


@pytest.mark.parametrize(
    ("text", "found", "relation"),
    [
        ("During the Term, Buyer shall not compete.", "During the Term", "during"),
        (
            "It is granted for the term of this Agreement.",
            "for the term of this Agreement",
            "during",
        ),
        ("Seller agrees during the Term not to compete.", "during the Term", "during"),
        ("Buyer shall during the Term purchase the Goods.", "during the Term", "during"),
        ("Seller will throughout the Term maintain its stock.", "throughout the Term", "during"),
        ("It is sent during business days to the address below.", "during business days", "during"),
        (
            "It pays during the Term and any renewal of it.",
            "during the Term and any renewal of it",
            "during",
        ),
        ("It applies throughout the Initial Term.", "throughout the Initial Term", "during"),
        (
            "Rent is paid until the works are complete.² 9. Next",
            "until the works are complete",
            "until",
        ),
        (
            "It is paid monthly, beginning on the Effective Date.",
            "beginning on the Effective Date",
            "from",
        ),
        (
            "Seller shall stop after the termination of this Deed.",
            "after the termination of this Deed",
            "after",
        ),
        (
            "Buyer shall return the Goods on termination of this Deed.",
            "on termination of this Deed",
            "upon",
        ),
        ("Seller shall deliver the shares at the Closing.", "at the Closing", "upon"),
        ("Interest is payable on the due date.", "on the due date", "upon"),
        ("Upon completion of the works, Buyer shall pay.", "Upon completion of the works", "upon"),
    ],
)
def test_event_periods(text: str, found: str, relation: str) -> None:
    (item,) = lexnext.extract(text, locale="en", kinds={"period.event"}).extractions
    assert item.text == found
    assert isinstance(item.value, EventPeriod)
    assert item.value.relation == relation


@pytest.mark.parametrize(
    "text",
    [
        "Seller may sell throughout the Territory.",
        "It is no cause for termination of the Term.",
        "Prices are based upon delivery to the port.",
        "Buyer shall pay within 10 days after the termination of this Deed.",
        "Buyer shall reply promptly upon receipt of the notice.",
        "Fees paid during the 12 months before the claim are the limit.",
    ],
)
def test_no_event_period(text: str) -> None:
    assert not lexnext.extract(text, locale="en", kinds={"period.event"}).extractions


@pytest.mark.parametrize(
    ("text", "event"),
    [
        (
            "Tell us within [XX hours - agreed with the council] of becoming aware.",
            "becoming aware",
        ),
        ("Tell us within [XX days or XX weeks - delete as appropriate].", None),
        ("It lasts for [insert number] years from the date of this Deed.", "the date of this Deed"),
    ],
)
def test_blanks_in_templates(text: str, event: str | None) -> None:
    (item,) = lexnext.extract(text, locale="en", kinds={"deadline"}).extractions
    assert isinstance(item.value, DeadlineRule)
    assert item.value.offset is None or item.value.offset.count is None
    assert [text[part.start : part.end] for part in item.parts_of("trigger")] == (
        [event] if event else []
    )


@pytest.mark.parametrize(
    ("text", "counts"),
    [
        ("Report at 60, 90, and 120 days after the Closing.", [60, 90, 120]),
        ("Report at 30, 60 or 90 days after the Closing.", [30, 60, 90]),
        ("Pay $5,000, 30 days after the Closing.", [30]),
        ("Pay USD5,000, 30 days after the Closing.", [30]),
        ("Pay 10 to 20 days after the Closing.", [20]),
    ],
)
def test_lists_of_periods(text: str, counts: list[int]) -> None:
    periods = scan(text).periods
    assert [period.quantity.count for period in periods] == [Decimal(count) for count in counts]
    assert all(period.link and period.link.trigger for period in periods)


def test_limits_without_a_named_event() -> None:
    (period,) = scan("A copy is sent by mail on the next business day.").periods
    assert period.quantity.count == 1
    assert period.link is not None
    assert (period.link.relation, period.link.limit) == ("after", "exact")
    (cue,) = scan("Buyer may end it with immediate effect.").cues
    assert cue.link.limit == "prompt"
    text = "The ramps are fixed by the year 2030."
    (cue,) = scan(text).cues
    assert cue.link.trigger is not None
    assert text[slice(*cue.link.trigger)] == "the year 2030"


def test_time_to_cure_after_notice() -> None:
    text = (
        "It may sue following written notice to Buyer of the breach and a period of 10 days in "
        "which Buyer has the opportunity to cure it."
    )
    (period,) = scan(text).periods
    assert period.link is not None
    assert (period.link.relation, period.link.limit) == ("after", "max")
    assert period.link.trigger is not None
    assert text[slice(*period.link.trigger)] == "written notice to Buyer of the breach"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("the first day of March One thousand nine hundred and sixty", DateValue(1960, 3, 1)),
        ("this 3rd day of June nineteen hundred and ninety-five", DateValue(1995, 6, 3)),
        ("5 May two thousand and four", DateValue(2004, 5, 5)),
        ("March 5, nineteen sixty", DateValue(1960, 3, 5)),
    ],
)
def test_years_in_words(text: str, value: DateValue) -> None:
    (mention,) = scan(text).dates
    assert mention.value == value
    assert text.endswith(text[mention.start : mention.end])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is reviewed every three years.", "three years"),
        ("It is reviewed every six (6) months.", "six (6) months"),
        ("Pay every 30 days.", "30 days"),
        (
            "Reply within [ fill-in ] calendar days of receipt.",
            "[ fill-in ] calendar days",
        ),
        ("The lease is for ........... months from today.", "........... months"),
    ],
)
def test_durations_in_intervals_and_blanks(text: str, expected: str) -> None:
    (item,) = lexnext.extract(text, locale="en", kinds={"duration"}).extractions
    assert item.text == expected


@pytest.mark.parametrize(
    "text",
    [
        "It pays every month.",
        "It pays one-quarter of the sum.",
        "It runs on a month to month basis.",
        "every other week",
    ],
)
def test_no_durations(text: str) -> None:
    assert not lexnext.extract(text, locale="en", kinds={"duration"}).extractions
