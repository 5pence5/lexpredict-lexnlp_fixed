"""An event can be named several times or have a date written beside it."""

from __future__ import annotations

from datetime import date, timedelta
from itertools import product

import lexnext
from lexnext import DateValue
from lexnext.extractors.deadlines.contract import DefinedDate, names_term
from lexnext.extractors.deadlines.lookup import Definitions
from lexnext.extractors.deadlines.timeline import timeline


def test_names_that_include_their_own_prefix_or_suffix() -> None:
    names = [
        "Closing",
        "The Closing",
        "Closing Date",
        "Date of the Closing",
        "Closing hereof",
        "The Closing Date of this Agreement",
        "Closing",
        "Signing Date",
    ]
    entries = [
        DefinedDate(i, i + 1, name, DateValue(2026, 2, i + 1), i, i + 1)
        for i, name in enumerate(names)
    ]
    index = Definitions(entries)
    for prefix, name, suffix in product(
        ["", "the ", "the date of ", "date of the ", "the date of the ", "on the "],
        [*names, "CLOSING", "closing", "S\u0131gning Date", "Missing"],
        ["", " hereof", " of THIS Agreement", " Missing", " or the sale"],
    ):
        words = prefix + name + suffix
        assert index.matching(words) == [d for d in entries if names_term(d.term, words)]


def test_a_long_schedule_keeps_the_right_dates_and_links() -> None:
    dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(80)]
    names = [f"Stage {100 + i} Closing Date" for i in range(len(dates))]
    written = [day.strftime("%m/%d/%Y") for day in dates]
    text = "\n".join(
        [f'"{name}" means {day}.' for name, day in zip(names, written, strict=True)]
        + [f"Pay within 5 days after the {name}." for name in reversed(names)]
    )
    entries = timeline(text)
    assert [e.due.date for e in entries if e.due] == [
        day + timedelta(days=5) for day in reversed(dates)
    ]
    result = lexnext.extract(text, locale="en", kinds={"deadline", "date"})
    by_id = {e.id: e.text for e in result}
    assert {
        by_id[r.source_id]: by_id[r.target_id] for r in result.relations if r.kind == "anchored_to"
    } == {f"5 days after the {name}": day for name, day in zip(names, written, strict=True)}


def test_an_ambiguous_term_never_chooses_the_first_definition() -> None:
    text = (
        '"Delivery Date" means July 1, 2026. "The Delivery Date" means July 9, 2026. '
        "Pay within 5 days after the Delivery Date."
    )
    (entry,) = timeline(text)
    assert entry.missing_code == "conflict"
    result = lexnext.extract(text, locale="en", kinds={"deadline", "date"})
    assert not any(link.kind == "anchored_to" for link in result.relations)
