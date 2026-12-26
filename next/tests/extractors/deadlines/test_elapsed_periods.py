"""Short periods and clock units written together."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, Inexact, Rounded, localcontext

import pytest

from lexnext import extract
from lexnext.extractors.deadlines.quantities import find_quantities
from lexnext.extractors.deadlines.timeline import timeline


@pytest.mark.parametrize(
    ("phrase", "elapsed"),
    [
        ("15 seconds", 15),
        ("one (1) second", 1),
        ("a second", 1),
        ("1.25 seconds", 1.25),
        ("1 hour and 30 minutes", 5400),
        ("2 hours and 15 seconds", 7215),
        ("one hour, 2 minutes and 3 seconds", 3723),
        ("two minutes plus half a second", 120.5),
    ],
)
def test_digits_and_written_units_reach_the_same_instant(phrase, elapsed):
    start = datetime(2026, 12, 31, 23, 59, 58, tzinfo=UTC)
    text = f"Pay within {phrase} after Closing."
    (entry,) = timeline(text, {"Closing": start})
    assert entry.certain
    assert entry.due.date == start + timedelta(seconds=elapsed)
    (quantity,) = extract(text, locale="en", kinds=["duration"]).of_kind("duration")
    assert quantity.text == phrase


@pytest.mark.parametrize(
    "text",
    [
        "Give a second notice.",
        "Execute a second amendment.",
        "The shares rank as a second class of securities.",
        "The second quarter ends on 30 June.",
        "Send a second request for payment.",
        "Notify a second party of the dispute.",
        "Pay on the second Business Day.",
    ],
)
def test_second_as_an_ordinal_never_starts_a_clock(text):
    assert all(q.unit != "second" for q in find_quantities(text))


def test_disagreements_survive_conversion_to_the_smallest_unit():
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = context.traps[Rounded] = True
        text = "Pay within one (2) hour and five (5) minutes after Closing."
        (quantity,) = find_quantities(text)
        (result,) = timeline(text, {"Closing": datetime(2026, 12, 30)})
        assert quantity.count == 125
        assert quantity.conflict == 65
        assert not result.certain
        assert result.due.date == datetime(2026, 12, 30, 2, 5)
        assert any("65" in note and "125" in note for note in result.due.doubts)
        (fraction,) = find_quantities("one hundred and twenty minutes and half a second")
        assert fraction.count == Decimal("7200.5")


def test_days_and_clock_units_cannot_always_be_combined():
    (quantity,) = find_quantities("one day and two hours")
    assert quantity.mixed
    assert quantity.count is None
    (missing,) = timeline("Pay within ten seconds of Closing.", {"Closing": date(2026, 1, 1)})
    assert missing.missing_code == "event_time"
