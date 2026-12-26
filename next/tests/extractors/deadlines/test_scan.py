"""Finding times and tying them to events. The sentences are made up for these tests."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext import DateValue
from lexnext.extractors.deadlines.contract import read_contract_time
from lexnext.extractors.deadlines.dates import find_dates, find_recurring
from lexnext.extractors.deadlines.events import event_type, role_of
from lexnext.extractors.deadlines.quantities import find_quantities
from lexnext.extractors.deadlines.scan import scan


@pytest.mark.parametrize(
    ("text", "count", "unit", "business"),
    [
        ("thirty (30) days", 30, "day", False),
        ("30 (thirty) days", 30, "day", False),
        ("ten-day period", 10, "day", False),
        ("twenty-four (24) months", 24, "month", False),
        ("one hundred and eighty (180) days", 180, "day", False),
        ("five (5) Business Days", 5, "day", True),
        ("three London banking days", 3, "day", True),
        ("1,095 days", 1095, "day", False),
        ("60t h day", 60, "day", False),
        ("the third (3rd) Business Day", 3, "day", True),
        ("half an hour", Decimal("0.5"), "hour", False),
        ("1.5 years", Decimal("1.5"), "year", False),
        ("[***] days", None, "day", False),
        ("____ (__30__) days", 30, "day", False),
    ],
)
def test_amounts(text: str, count: Decimal | int | None, unit: str, business: bool) -> None:
    (found,) = find_quantities(text)
    assert (found.count, found.unit, found.business) == (count, unit, business)
    assert found.low is None


def test_ranges_and_disagreements() -> None:
    (found,) = find_quantities("six (6) to nine (9) months")
    assert (found.low, found.count) == (6, 9)
    (found,) = find_quantities("thirty (60) days")
    assert (found.count, found.conflict) == (60, 30)
    (found,) = find_quantities("30 calendar days")
    assert found.calendar


@pytest.mark.parametrize("text", ["a Business Day", "$30 days", "the second quarter", "[●] Week"])
def test_not_amounts(text: str) -> None:
    assert find_quantities(text) == []


@pytest.mark.parametrize(
    ("text", "relation", "limit", "trigger"),
    [
        (
            "within 10 days after receipt of written notice from the Licensor, the Licensee shall",
            "after",
            "max",
            "receipt of written notice from the Licensor",
        ),
        (
            "Within 30 days of the invoice date, Buyer shall pay.",
            "after",
            "max",
            "the invoice date",
        ),
        (
            "no later than 5 Business Days after it receives the report",
            "after",
            "max",
            "it receives the report",
        ),
        (
            "at least 90 days before the end of the Initial Term",
            "before",
            "min",
            "the end of the Initial Term",
        ),
        ("no later than 60 days prior to the renewal date", "before", "min", "the renewal date"),
        ("within 60 days prior to the renewal date", "before", "max", "the renewal date"),
        ("for two years following the Closing Date", "after", "exact", "the Closing Date"),
        (
            "on 30 days' prior written notice to the other party",
            "notice",
            "exact",
            "prior written notice to the other party",
        ),
        ("not less than 30 days' notice of termination", "notice", "min", "notice of termination"),
        ("30 days' written notice prior to the Closing", "before", "exact", "the Closing"),
        ("within 10 days thereafter", "after", "max", "thereafter"),
        (
            "after 12 months have elapsed since the Effective Date",
            "after",
            "min",
            "the Effective Date",
        ),
        (
            "by the tenth day following the close of each month",
            "after",
            "max",
            "the close of each month",
        ),
        ("on or before the 5th Business Day preceding the hearing", "before", "min", "the hearing"),
        ("on the third Business Day after mailing", "after", "exact", "mailing"),
        ("12 months beginning on the Effective Date", "after", "exact", "the Effective Date"),
        (
            "Upon receipt of notice, the Licensee shall have 10 days to cure.",
            "after",
            "max",
            "receipt of notice",
        ),
        (
            "If Buyer disputes an invoice, Seller has 20 days to respond.",
            "after",
            "max",
            "Buyer disputes an invoice",
        ),
        (
            "shall survive termination of this Agreement for a period of 3 years.",
            "after",
            "exact",
            "termination of this Agreement",
        ),
        (
            "within 10 days after the later of (a) the Closing and (b) receipt of payment.",
            "after",
            "max",
            "the later of (a) the Closing and (b) receipt of payment",
        ),
        (
            "within 10 days after receipt of notice to cure the breach",
            "after",
            "max",
            "receipt of notice",
        ),
        (
            "within 5 days after its failure to pay any sum",
            "after",
            "max",
            "its failure to pay any sum",
        ),
        ("the breach is not cured within 30 days", "after", "max", None),
        ("invoices more than 30 days past due", "after", "min", None),
        ("on the third anniversary of the Effective Date", "after", "exact", "the Effective Date"),
        (
            "Tenant shall, within 10 days after the Effective Date and at its cost, insure",
            "after",
            "max",
            "the Effective Date",
        ),
    ],
)
def test_links(text: str, relation: str, limit: str, trigger: str | None) -> None:
    (item,) = (p for p in scan(text).periods if p.link)
    assert item.link is not None
    found = text[slice(*item.link.trigger)] if item.link.trigger else None
    assert (item.link.relation, item.link.limit, found) == (relation, limit, trigger)


@pytest.mark.parametrize(
    "text",
    [
        "for a term of five years.",
        "successive one-year periods",
        "within such 30-day period",
        "no more than 5 days per month",
        "records for the first 90 days of the Term",
    ],
)
def test_periods_that_stand_alone(text: str) -> None:
    assert [p.link for p in scan(text).periods] == [None]


def test_range_of_notice() -> None:
    text = "not more than 60 days nor less than 30 days before the Expiry Date"
    (item,) = scan(text).periods
    assert item.link is not None
    assert (item.quantity.low, item.quantity.count) == (30, 60)
    assert (item.link.relation, item.link.limit) == ("before", "range")


@pytest.mark.parametrize(
    ("text", "limit", "trigger"),
    [
        (
            "shall notify Seller promptly after discovery of the defect.",
            "prompt",
            "discovery of the defect",
        ),
        ("payable no later than the Closing Date.", "max", "the Closing Date"),
        ("deliver the goods by June 1, 2026.", "max", "June 1, 2026"),
        ("and promptly thereafter return it.", "prompt", "thereafter"),
    ],
)
def test_cues(text: str, limit: str, trigger: str) -> None:
    (cue,) = scan(text).cues
    assert cue.link.trigger is not None
    assert (cue.link.limit, text[slice(*cue.link.trigger)]) == (limit, trigger)


@pytest.mark.parametrize(
    "text",
    [
        "signed by the first party",
        "by reason of delay",
        "increased by 5 percent",
        "sent by first-class mail",
    ],
)
def test_not_cues(text: str) -> None:
    assert scan(text).cues == ()


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("January 5, 2020", DateValue(2020, 1, 5)),
        ("5th day of March, 1999", DateValue(1999, 3, 5)),
        ("twenty-second day of June, 2001", DateValue(2001, 6, 22)),
        ("22nd day of June, 2001", DateValue(2001, 6, 22)),
        ("Twelfth day of May, Nineteen hundred and twenty-three", DateValue(1923, 5, 12)),
        (
            "second day of July in the year of Our Lord one thousand nine hundred and nineteen",
            DateValue(1919, 7, 2),
        ),
        ("20th day of Friday, March 2020", DateValue(2020, 3, 20)),
        ("23rd of January of 1996", DateValue(1996, 1, 23)),
        ("1July 2015", DateValue(2015, 7, 1)),
        ("first day of July", DateValue(None, 7, 1)),
        ("5 March 1999", DateValue(1999, 3, 5)),
        ("March 2004", DateValue(2004, 3)),
        ("December 31", DateValue(None, 12, 31)),
        ("2020-02-29", DateValue(2020, 2, 29)),
        ("12/31/98", DateValue(1998, 12, 31)),
        ("Sept. 3, 2015", DateValue(2015, 9, 3)),
        ("14^(th) day of October, 2014", DateValue(2014, 10, 14)),
        ("13/th/ day of March, 1987", DateValue(1987, 3, 13)),
        ("December 1^(st), 2005", DateValue(2005, 12, 1)),
        ("4TH day of MARCH, 1987", DateValue(1987, 3, 4)),
        ("____ day of June, 2001", None),
        ("March [●], 2018", None),
        ("February 30, 2020", None),
    ],
)
def test_dates(text: str, value: DateValue | None) -> None:
    (found,) = find_dates(text)
    if value is None and "[" in text:
        assert found.value is None or found.value.day is None
    else:
        assert found.value == value
    assert text[found.start : found.end] == text


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("made the 5th day of March, 1999.", "5th day of March, 1999"),
        ("made the7th day of October, 1983.", "7th day of October, 1983"),
        ("_____June 16, 2023_____", "June 16, 2023"),
        ("dated as of _April 20_, 2009", "April 20_, 2009"),
    ],
)
def test_a_date_starts_after_its_article(text: str, words: str) -> None:
    (found,) = find_dates(text)
    assert text[found.start : found.end] == words


def test_ambiguous_date_gives_both_readings() -> None:
    (found,) = find_dates("3/4/2020")
    assert found.value == DateValue(2020, 3, 4)
    assert found.alternatives == (DateValue(2020, 4, 3),)


@pytest.mark.parametrize("text", ["ACME INC, 10-K, 3/30/2020", "Section 1.1.62", "you may 5"])
def test_not_dates(text: str) -> None:
    assert find_dates(text) == []


@pytest.mark.parametrize(
    ("text", "interval", "unit"),
    [
        ("monthly", 1, "month"),
        ("semi-annually", 6, "month"),
        ("every six months", 6, "month"),
        ("each calendar quarter", 1, "quarter"),
        ("per annum", 1, "year"),
        ("every other week", 2, "week"),
        ("the first day of each month", 1, "month"),
        ("the first day of January, April, July and October", 1, "quarter"),
        ("month-to-month", 1, "month"),
    ],
)
def test_recurring(text: str, interval: int, unit: str) -> None:
    (found,) = find_recurring(text)
    assert (found.interval, found.unit) == (interval, unit)
    assert text[found.start : found.end] == text


def test_names_are_not_recurring() -> None:
    assert find_recurring("shall pay the Annual Fee") == []


@pytest.mark.parametrize(
    ("words", "calendars", "unknown"),
    [
        (
            (
                "a day other than a Saturday, Sunday or a day on which banks in New York or "
                "London are closed"
            ),
            ("US-NY", "GB-ENG"),
            (),
        ),
        ("any day other than a Saturday, Sunday or federal holiday", ("US-FEDERAL",), ()),
        ("a day on which banks in New York, New York, USA are open", ("US-NY",), ()),
        ("a day on which banks in Tokyo are open for business", ("WEEKENDS",), ("Tokyo",)),
        ("any day other than a Saturday or Sunday", ("WEEKENDS",), ()),
    ],
)
def test_business_day_definitions(
    words: str, calendars: tuple[str, ...], unknown: tuple[str, ...]
) -> None:
    rules = read_contract_time(f'"Business Day" means {words}.', ())
    (rule,) = rules.business_days
    assert (rule.calendars, rule.unknown_places) == (calendars, unknown)


def test_business_day_defined_elsewhere() -> None:
    text = '"Business Day" has the meaning given in the Credit Agreement.'
    assert read_contract_time(text, ()).business_days == ()


@pytest.mark.parametrize(
    ("text", "roll", "scope"),
    [
        (
            (
                "If a payment is due on a day that is not a Business Day, it shall be made on "
                "the next Business Day."
            ),
            "next",
            "payment",
        ),
        (
            (
                "If any period ends on a day that is not a Business Day, it ends on the "
                "preceding Business Day."
            ),
            "previous",
            "any",
        ),
        (
            (
                "If the last day falls on a Saturday, Sunday or holiday, the time is extended to "
                "the next business day."
            ),
            "next",
            "any",
        ),
    ],
)
def test_roll_clauses(text: str, roll: str, scope: str) -> None:
    (rule,) = read_contract_time(text, ()).rolls
    assert (rule.roll, rule.scope) == (roll, scope)


def test_defined_dates() -> None:
    text = 'dated as of March 5, 2020 (the "Effective Date"). "Closing Date" means June 1, 2020.'
    found = read_contract_time(text, tuple(find_dates(text))).defined_dates
    assert [(d.term, d.date) for d in found] == [
        ("Effective Date", DateValue(2020, 3, 5)),
        ("Closing Date", DateValue(2020, 6, 1)),
    ]


@pytest.mark.parametrize(
    ("words", "kind"),
    [
        ("receipt of notice of breach", "receipt"),
        ("the end of each calendar quarter", "period_end"),
        ("the later of (a) X and (b) Y", "choice"),
        ("June 1, 2020", "date"),
        ("thereafter", "earlier_reference"),
        ("the Effective Date", "effective_date"),
        ("a full moon", "other"),
    ],
)
def test_event_types(words: str, kind: str) -> None:
    assert event_type(words) == kind


@pytest.mark.parametrize(
    ("relation", "limit", "before", "after", "role"),
    [
        ("after", "max", "the breach is not cured within ", " after notice", "cure"),
        ("notice", "exact", "may terminate on ", "' notice", "notice"),
        ("before", "min", "shall give written notice at least ", " before expiry", "notice"),
        ("before", "exact", "fees paid in the ", " before the claim", "lookback"),
        ("before", "exact", "fees in the immediately preceding ", " before expiry", "lookback"),
        ("before", "exact", "shall deliver the goods ", " before closing", "performance"),
        ("before", "range", "deliver the goods between ", " before closing", "performance"),
        ("before", "exact", "pay the fee ", " before closing", "payment"),
        ("after", "exact", "shall survive for ", " after termination", "survival"),
        ("after", "max", "Buyer shall pay within ", " after receipt", "payment"),
        ("after", "max", "Seller shall reply within ", " after receipt", "performance"),
    ],
)
def test_roles(relation: str, limit: str, before: str, after: str, role: str) -> None:
    text = f"{before}30 days{after}"
    start = len(before)
    assert role_of(text, (start, start + 7), len(text), relation, limit) == role


@pytest.mark.parametrize("day", ["1 May 2026", "the 1st May 2026", "the 1st day of May 2026"])
def test_the_month_of_may_is_not_a_verb(day: str) -> None:
    text = f"The Buyer shall pay by {day}."
    (cue,) = scan(text).cues
    assert cue.link.trigger is not None
    assert text[slice(*cue.link.trigger)] == day
