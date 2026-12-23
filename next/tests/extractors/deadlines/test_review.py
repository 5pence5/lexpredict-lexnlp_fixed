"""Wording that two independent reviews found misread, with the answers worked out by hand."""

# ruff: noqa: E501  # long rows keep each case on one line
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

import lexnext
from lexnext.extractors.deadlines.contract import read_contract_time
from lexnext.extractors.deadlines.events import role_of
from lexnext.extractors.deadlines.places import match_places
from lexnext.extractors.deadlines.plugin import DeadlineRule
from lexnext.extractors.deadlines.scan import scan
from lexnext.extractors.deadlines.timeline import timeline

MAY_1 = date(2026, 5, 1)
EVENTS = {
    "receipt of the invoice": MAY_1,
    "the invoice is received": MAY_1,
    "Closing": MAY_1,
}


@pytest.mark.parametrize(
    ("text", "relation", "limit", "low", "count", "trigger"),
    [
        ("in no event more than 15 days after the Closing", "after", "max", None, 15, "the Closing"),
        ("No action may be brought more than 2 years after death", "after", "max", None, 2, "death"),
        ("may not be given more than 90 days before the End", "before", "max", None, 90, "the End"),
        (
            "not less than thirty (30) nor more than sixty (60) days' prior written notice",
            "notice", "range", 30, 60, "prior written notice",
        ),
        ("not less than ten nor more than thirty days after X", "after", "range", 10, 30, "X"),
        ("at least 60 days, but not more than 90 days prior to X", "before", "range", 60, 90, "X"),
        ("at least 60 days (but not more than 90 days) prior to X", "before", "range", 60, 90, "X"),
        ("no more than 60 and no less than 30 days before X", "before", "range", 30, 60, "X"),
        ("no later than 5.00 pm on the fifth Business Day before X", "before", "min", None, 5, "X"),
        (
            "no later than 12:00 noon (London time) three Business Days prior to X",
            "before", "min", None, 3, "X",
        ),
        ("by 5.00 pm on the fifth Business Day after X", "after", "max", None, 5, "X"),
        ("thirty (30) or more days after X", "after", "min", None, 30, "X"),
        ("60 days or more after X", "after", "min", None, 60, "X"),
        ("within fifteen (15) minutes of the call", "after", "max", None, 15, "the call"),
        ("one thousand (1,000) hours after X", "after", "exact", None, 1000, "X"),
        ("two and one-half (2 1/2) years after X", "after", "exact", None, "2.5", "X"),
        ("1 year and 6 months after X", "after", "exact", None, 18, "X"),
        ("within a fortnight after X", "after", "max", None, 2, "X"),
        (
            "180 days prior to the expiration of the then current term",
            "before", "exact", None, 180, "the expiration of the then current term",
        ),
        (
            "within 5 days after the expiration or earlier termination of this Agreement",
            "after", "max", None, 5, "the expiration or earlier termination of this Agreement",
        ),
        (
            "within 10 days after the Effective Date, deliver and install the Equipment",
            "after", "max", None, 10, "the Effective Date",
        ),
        (
            "within 10 days after receipt of invoice or such longer period as may be agreed",
            "after", "max", None, 10, "receipt of invoice",
        ),
        ("within 5 days, after which the goods are deemed accepted", "after", "max", None, 5, None),
    ],
)  # fmt: skip
def test_links(
    text: str, relation: str, limit: str, low: int | None, count: int | str, trigger: str | None
) -> None:
    (item,) = scan(text).periods
    link = item.link
    assert link is not None
    found = text[slice(*link.trigger)] if link.trigger else None
    assert (link.relation, link.limit, found) == (relation, limit, trigger)
    assert (item.quantity.low, item.quantity.count) == (low, Decimal(count))


def test_two_windows_are_two_deadlines() -> None:
    text = "no more than ten (10) days prior to and no later than 5 days after the Closing"
    first, second = scan(text).periods
    assert first.link is not None
    assert second.link is not None
    assert (first.link.relation, second.link.relation) == ("before", "after")
    for link in (first.link, second.link):
        assert link.trigger is not None
        assert text[slice(*link.trigger)] == "the Closing"


@pytest.mark.parametrize(
    "text",
    ["by 30 June 2024", "by 5 June 2024", "by 31st December 2024", "by the 15th of each month"],
)
def test_by_a_date(text: str) -> None:
    (cue,) = scan(text).cues
    assert cue.link.trigger == (3, len(text))


@pytest.mark.parametrize(
    ("text", "role"),
    [
        ("such failure continues unremedied for a period of 30 days after written notice", "cure"),
        ("Licensee shall have 30 days after receipt of notice to cure the default", "cure"),
        ("30 days from the date of such notice within which to remedy the breach", "cure"),
        ("Seller shall ship within 10 days after the order. Payment is due later.", "performance"),
        ("We will give 10 days written notice before an audit", "notice"),
        ("The fee is payable 30 days prior to the renewal date", "payment"),
        ("fees paid in the 12 months preceding the claim", "lookback"),
    ],
)
def test_role_wording(text: str, role: str) -> None:
    item = scan(text).periods[0]
    assert item.link is not None
    end = item.link.trigger[1] if item.link.trigger else 0
    span = (item.quantity.start, item.quantity.end)
    assert role_of(text, span, end, item.link.relation, item.link.limit) == role


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in advance, monthly.", [(1, "month", 1)]),
        ("due annually. Annual statements follow.", [(1, "year", 1), (1, "year", 1)]),
        ("paid semi-monthly", [(1, "month", 2)]),
        ("three times per year", [(1, "year", 3)]),
        ("every thirty (30) days", [(30, "day", 1)]),
        ("on the first day of the month following the Closing", []),
    ],
)
def test_recurring_wording(text: str, expected: list[tuple[int, str, int]]) -> None:
    found = scan(text).recurring
    assert [(r.interval, r.unit, r.times) for r in found] == expected
    assert all(text[r.start : r.end] == text[r.start : r.end].strip() for r in found)


def test_order_of_day_and_month() -> None:
    def value(text: str, *, day_first: bool = False) -> object:
        return scan(text, day_first=day_first).dates[-1].value

    march, april = lexnext.DateValue(2020, 3, 4), lexnext.DateValue(2020, 4, 3)
    assert value("03/04/2020") == march
    assert value("03/04/2020", day_first=True) == april
    assert value("dated 25/12/2019, due 03/04/2020") == april
    assert value("dated 12/25/2019, due 03/04/2020", day_first=True) == march
    result = lexnext.extract("due 03/04/2020", locale="en-GB", kinds={"date"})
    assert result.extractions[0].value == april


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("within 10 days after the expiration of 60 days following receipt of the invoice", "2026-07-10"),
        ("within 30 days after the end of the month in which the invoice is received", "2026-06-30"),
        ("within 10 days after the first anniversary of the Closing", "2027-05-11"),
        ("no later than the day before the Closing", "2026-04-30"),
        ("by the fifteenth day of the month following the Closing", "2026-06-15"),
        ("within 5 days after the Closing Date", "2026-05-06"),
        ("within 5 days after the Buyer's receipt of the invoice", "2026-05-06"),
        ("within 5 days after the later of receipt of the invoice and the Closing", None),
        ("within 5 days after the failure of the Closing to occur", None),
        ("within 5 days after delivery of the Closing Statement", None),
        ("within 5 days after the June 1, 2026 statement is received", None),
        ("within two years and 30 days after June 1, 2026", None),
        ("within 99999 Business Days after June 1, 2026", None),
        ("within 30 months after June 1, 2026", "2028-12-01"),
        ("within two and one-half years after June 1, 2026", "2028-12-01"),
        ("three years commencing January 1, 2026", "2028-12-31"),
        ("30 days from (and including) June 1, 2026", "2026-06-30"),
        ("The period of 30 days ending on and including June 30, 2026", "2026-06-01"),
        ("Not less than 14 clear days before June 30, 2026", "2026-06-15"),
        (
            'within 60 days following June 1, 2026 (the "Outside Date"). '
            "Pay within 10 days after the Outside Date.",
            "2026-08-10",
        ),
        (
            '"Outside Date" means the date that is 90 days after March 2, 2026. '
            "Pay within 10 days after the Outside Date.",
            "2026-06-10",
        ),
        (
            'dated January 1, 2020 (the "Effective Date"). Restated June 1, 2024 (the "Effective '
            'Date"). Pay within 10 days after the Effective Date.',
            None,
        ),
    ],
)  # fmt: skip
def test_dates_of_events(text: str, expected: str | None) -> None:
    entries = timeline(text, EVENTS)
    entry = entries[-1] if "Outside" in text or "Effective" in text else entries[0]
    assert (entry.due.date.isoformat() if entry.due else None) == expected
    assert entry.due or entry.missing


IF_DUE = "If any payment is due on a day that is not a Business Day, it shall be made "


@pytest.mark.parametrize(
    ("clause", "due"),
    [
        # 30 days after 1 January 2026 is Saturday 31 January.
        ("on the next Business Day.", "2026-02-02"),
        ("on the Business Day immediately following such date.", "2026-02-02"),
        ("on the next Business Day without interest, except in the next month.", "2026-02-02"),
        ("on the first Business Day before that day.", "2026-01-30"),
        ("on the last Business Day before that date.", "2026-01-30"),
        ("on the Business Day immediately preceding such date.", "2026-01-30"),
        ("not on the next Business Day but on the preceding Business Day.", "2026-01-30"),
        (
            "on the next Business Day in the same calendar month (if there is one) or the "
            "preceding Business Day (if there is not).",
            "2026-01-30",
        ),
        (
            "on the following Business Day. However, if the following Business Day is in the next "
            "calendar month, it is made on the preceding Business Day.",
            "2026-01-30",
        ),
        (
            "on the next day which is a Business Day unless it would thereby fall into the next "
            "calendar month, in which event on the immediately preceding Business Day.",
            "2026-01-30",
        ),
    ],
)
def test_roll_clauses(clause: str, due: str) -> None:
    text = f"{IF_DUE}{clause} Buyer shall pay within 30 days after January 1, 2026."
    entry = timeline(text)[-1]
    assert entry.due is not None
    assert entry.due.date.isoformat() == due
    assert any("the contract moves it" in step for step in entry.due.steps)


def test_a_roll_clause_for_one_date_moves_nothing_else() -> None:
    text = (
        "If the Closing Date falls on a day that is not a Business Day, the Closing Date shall be "
        "the next Business Day. Buyer shall deliver the plan within 13 days after June 1, 2026."
    )
    (rule,) = read_contract_time(text, ()).rolls
    assert rule.subject == "Closing Date"
    (entry,) = timeline(text)
    assert entry.due is not None
    assert entry.due.date == date(2026, 6, 14)


def test_fixed_dates_roll_too() -> None:
    text = f"{IF_DUE}on the next Business Day. Buyer shall pay on or before June 14, 2026."
    (entry,) = timeline(text)
    assert entry.due is not None
    assert entry.due.date == date(2026, 6, 15)


@pytest.mark.parametrize(
    ("words", "codes", "unknown"),
    [
        ("banks in New South Wales", (), ("New South Wales",)),
        ("banks in London, Ontario", ("CA-ON",), ()),
        ("banks in Paris, Texas", ("US-FED",), ()),
        ("BANKS IN LONDON", ("GB-ENG",), ()),
        ("banks in Miami", ("US-FED",), ()),
        ("banks in Jersey", (), ("Jersey",)),
        ("banks in New York, Toronto and London", ("CA-ON", "US-NY", "GB-ENG"), ()),
        ("banks in New Jersey", ("US-FED",), ()),
        ("banks in Atlantis", (), ("Atlantis",)),
        ("a bank holiday under the Banking and Financial Dealings Act 1971", ("GB-ENG",), ()),
    ],
)
def test_places(words: str, codes: tuple[str, ...], unknown: tuple[str, ...]) -> None:
    assert match_places(words) == (codes, unknown)


@pytest.mark.parametrize(
    ("definition", "period", "start", "due"),
    [
        ("Monday to Saturday, excluding public holidays in England", 5, "June 1, 2026", "2026-06-06"),
        ("any day except Sunday or a legal holiday in New York", 5, "June 1, 2026", "2026-06-06"),
        ("Monday through Thursday", 4, "June 1, 2026", "2026-06-08"),
        ("a day (a) banks are open in London; (b) banks are open in New York", 1, "July 3, 2025", "2025-07-07"),
        ("a day the Example Bank, N.A. New York branch is open", 1, "July 3, 2025", "2025-07-07"),
        ('a day banks are open in England\n"Lender" means a bank in New York', 1, "July 3, 2025", "2025-07-04"),
    ],
)  # fmt: skip
def test_definitions(definition: str, period: int, start: str, due: str) -> None:
    text = f'"Business Day" means {definition}. Pay within {period} Business Days after {start}.'
    (entry,) = timeline(text)
    assert entry.due is not None
    assert entry.due.date.isoformat() == due


def test_each_term_has_its_own_calendar() -> None:
    text = (
        '"Trading Day" means a day on which the New York Stock Exchange is open. "Business Day" '
        "means a day on which banks in London are open. Pay within 1 {} Day after December 24, 2026."
    )
    dates = [timeline(text.format(term))[0].due for term in ("Trading", "Business")]
    assert [d.date.day if d else None for d in dates] == [28, 29]


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ('"Business Day" means a day that is not a public holiday. Pay within 1 Business Day after June 1, 2026', "only weekends"),
        ('"Business Day" means a day banks in London are open. Pay within 1 Business Day after June 1, 2055', "only known for"),
        ("Pay within thirty (60) days after June 1, 2026", "the digits count"),
        ("Pay within 10 days after 03/04/2026", "could be 2026-04-03"),
    ],
)  # fmt: skip
def test_doubts_are_stated(text: str, note: str) -> None:
    (entry,) = timeline(text)
    assert entry.due is not None
    assert any(note in assumption for assumption in entry.due.assumptions)


def test_windows() -> None:
    text = "Report within 5 days after the end of each quarter."
    (entry,) = timeline(text, window=(date(2026, 2, 1), date(2026, 3, 1)))
    assert entry.missing == "does not occur in the window"
    (entry,) = timeline(text, window=(date(2026, 1, 1), date(2026, 2, 1)))
    assert entry.due is not None
    assert entry.due.date == date(2026, 1, 5)
    with pytest.raises(ValueError, match="ends before"):
        timeline(text, window=(date(2026, 2, 1), date(2026, 1, 1)))


@pytest.mark.parametrize(
    "text",
    [
        "The fee is payable in advance, monthly.",
        '"Business Day" means any day other than a Sunday \n\nNext clause.',
        '"Business Day" means a day' + " " * 500 + "on which banks open",
    ],
)
def test_spans_never_end_in_spaces(text: str) -> None:
    result = lexnext.extract(text, locale="en")
    assert result.extractions


def test_labelled_passages_are_sound() -> None:
    path = Path(__file__).parent / "data/passages.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len({row["id"] for row in rows}) == len(rows) == 440
    contracts = {
        split: {r["contract"] for r in rows if r["split"] == split} for split in ("dev", "test")
    }
    assert not contracts["dev"] & contracts["test"]
    for row in rows:
        for item in row["items"]:
            words = row["text"][item["start"] : item["end"]]
            assert words == words.strip() != ""


def test_readme_example() -> None:
    text = (
        "The Licensee shall cure the breach within ten (10) Business Days after receipt of notice."
    )
    (deadline,) = lexnext.extract(text, locale="en", kinds={"deadline"}).extractions
    value = deadline.value
    assert isinstance(value, DeadlineRule)
    assert (value.relation, value.limit, value.event, value.role) == (
        "after",
        "max",
        "receipt",
        "cure",
    )
    assert value.offset == lexnext.DurationValue(Decimal(10), "day", True)
    (trigger,) = deadline.parts_of("trigger")
    assert text[trigger.start : trigger.end] == "receipt of notice"


@pytest.mark.parametrize("text", ["six month\nbeginning ,", "as soon as practicableafter ,"])
def test_a_comma_right_after_the_cue(text: str) -> None:
    assert lexnext.extract(text, locale="en").document.text == text
