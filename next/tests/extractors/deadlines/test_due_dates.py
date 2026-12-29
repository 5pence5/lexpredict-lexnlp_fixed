"""Faults found by working out due dates on real contracts. The texts here are invented."""

# ruff: noqa: E501  # one case to a line
from __future__ import annotations

from datetime import date

import pytest

import lexnext
from lexnext.extractors.deadlines.calendars import get_calendar
from lexnext.extractors.deadlines.contract import read_contract_time
from lexnext.extractors.deadlines.plugin import BusinessDayValue
from lexnext.extractors.deadlines.scan import scan
from lexnext.extractors.deadlines.timeline import TimelineEntry, timeline

US = get_calendar("US-FEDERAL")
EFFECTIVE = 'This Agreement is made as of January 9, 2020 (the "Effective Date"). '


def test_a_named_period_does_not_hide_a_later_named_date() -> None:
    text = (
        'Closing is 90 days after March 2, 2026 (the "Outside Date"). '
        'Funding begins on May 5, 2026 (the "Funding Date").'
    )
    found = scan(text, day_first=False, cues=True)
    contract = read_contract_time(text, found.dates, found.periods)
    assert [d.term for d in contract.defined_periods] == ["Outside Date"]
    assert [d.term for d in contract.defined_dates] == ["Funding Date"]


def due(entry: TimelineEntry) -> str | None:
    return entry.due.date.isoformat() if entry.due else None


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        (
            "The initial term of this Agreement shall begin on the Effective Date and continue "
            "for three (3) years.",
            "2022-12-09",
        ),
        ('The initial term ("Initial Term") shall be for one year commencing on May 1, 2021.', "2022-03-31"),
        (
            "The term of this Agreement shall commence on the Effective Date and, subject to its "
            "provisions, shall continue for an initial period of five (5) years.",
            "2024-12-09",
        ),
        ("The Initial Term shall expire on December 31, 2023.", "2023-12-01"),
        ("The Initial Term shall end on the third anniversary of the Effective Date.", "2022-12-10"),
        ("The Initial Term shall end on the five (5) year anniversary of the Effective Date.", "2024-12-10"),
        (
            "Initial Term shall mean the Effective Date through the day prior to the second "
            "anniversary of the Effective Date.",
            "2021-12-09",
        ),
        ("This Agreement shall remain in effect for two years.", "2021-12-09"),
        # Not one clear end, or no end at all.
        (
            "The Initial Term shall end on the earlier of June 30, 2024 and the third anniversary "
            "of the Effective Date.",
            None,
        ),
        ("During the term of this Agreement and for two (2) years thereafter, no one competes.", None),
        ("The parties may extend the initial term of this Agreement for one year.", None),
        ("The Initial Term is two years. The initial term shall be for three years.", None),
    ],
)  # fmt: skip
def test_end_of_the_term(term: str, expected: str | None) -> None:
    text = f"{EFFECTIVE}{term} Notice is due at least 30 days before the expiration of the Initial Term."
    entry = timeline(text)[-1]
    assert due(entry) == expected
    assert not entry.certain
    if entry.due:
        assert any("renewed" in doubt for doubt in entry.due.doubts)


def test_a_named_term_and_an_unknown_start() -> None:
    text = (
        "The Cooperation Term shall be two years from May 1, 2013 to April 30, 2015. "
        "One month prior to the expiry of the Cooperation Term, the parties meet. "
        "The initial term shall be one year from the Launch Date. "
        "Notice is due 30 days before the end of the initial term."
    )
    entries = [
        entry for entry in timeline(text) if entry.trigger and "term" in entry.trigger.lower()
    ]
    assert due(entries[0]) == "2015-03-30"
    assert entries[1].missing == 'the term begins on "the Launch Date", and that date is not known'
    known = timeline(text, {"the Launch Date": date(2024, 3, 1)})
    assert due(known[-1]) == "2025-01-29"


@pytest.mark.parametrize(
    ("text", "event", "day", "expected"),
    [
        (
            "one year from the expiration of this Agreement for any reason whatsoever",
            "the expiration of this Agreement", date(2023, 4, 14), "2024-04-14",
        ),
        (
            "within 60 days of one Party notifying the other of a dispute shall be finally settled",
            "one Party notifying the other of a dispute", date(2021, 11, 10), "2022-01-09",
        ),
        (
            # The second anniversary itself does not satisfy "more than".
            "more than two years after the claim accrues or becomes known, whichever is later",
            "the claim accrues or becomes known, whichever is later", date(2022, 6, 20), "2024-06-21",
        ),
        (
            "on the last day of the month in which the fifth anniversary of the Closing falls",
            "the Closing", date(2019, 2, 28), "2024-02-29",
        ),
        (
            "the first business day that is at least 15 days from the notice date",
            "the notice date", date(2018, 12, 17), "2019-01-02",
        ),
        (
            "sixty (60) days (thirty (30) days in the event of non-payment) after written notice",
            "written notice", date(2024, 8, 30), "2024-10-29",
        ),
        ("written notice to the other Party of at least 3 months", "written notice to the other Party", date(2023, 11, 30), "2024-02-29"),
        ("on the first business day after such payment is due, plus 1%", "such payment is due", date(2016, 12, 30), "2017-01-03"),
        (
            "two business days after they have been deposited as certified mail, postage paid",
            "they have been deposited as certified mail, postage paid", date(2024, 1, 2), "2024-01-04",
        ),
        ("within 30 days prior to the date hereof and (ii) in accordance with law", "the date hereof", date(2024, 1, 31), "2024-01-01"),
        ("within180 days of the second assessment", "the second assessment", date(2019, 8, 31), "2020-02-27"),
        ("two ------- (2) years after the end of the year", "the end of the year", date(2021, 12, 31), "2023-12-31"),
        ("a period of twelve (12)         months from the Closing", "the Closing", date(2023, 2, 28), "2024-02-28"),
        # Other events that only begin with the same words.
        ("within 5 days after the Closing Conditions are met", "the Closing", date(2024, 1, 2), None),
        ("within 5 days after the notice period ends", "the notice", date(2024, 1, 2), None),
        ("within 5 days after the merger or the sale", "the merger", date(2024, 1, 2), None),
    ],
)  # fmt: skip
def test_events_given_by_the_caller(text: str, event: str, day: date, expected: str | None) -> None:
    assert due(timeline(text, {event: day}, calendar=US)[0]) == expected


def test_doubts_are_separate_from_routine_assumptions() -> None:
    text = "Pay within 10 Business Days after receipt of the invoice."
    events = {"receipt of the invoice": date(2024, 5, 1)}
    (guessed,) = timeline(text, events)
    (known,) = timeline(text, events, calendar=US)
    assert guessed.due is not None
    assert known.due is not None
    assert guessed.due.doubts == ("no holiday calendar was given, so only weekends are skipped",)
    assert (guessed.certain, known.certain) == (False, True)
    assert "the day of the event is not counted" in known.due.assumptions
    tokyo = '"Business Day" means a day on which banks in Tokyo and New York are open. ' + text
    assert "Tokyo" in str(timeline(tokyo, events)[0].due)
    assert not timeline(tokyo, events)[0].certain
    detail = "within 10 days after receipt of the invoice for the second shipment"
    assert not timeline(detail, events)[0].certain
    year = timeline(
        "the 12 months following the start of the Term", {"the start of the Term": date(2023, 3, 1)}
    )
    assert not year[0].certain


def test_a_notice_that_arrives_on_a_closed_day() -> None:
    text = (
        "Notice by fax is deemed given on the first Business Day after it is received, if received "
        "on other than a Business Day. Cure within 30 days after the Buyer notifies the Seller."
    )
    entry = timeline(text, {"the Buyer notifies the Seller": date(2024, 3, 30)})[-1]
    assert due(entry) == "2024-05-01"
    assert not entry.certain
    assert entry.due is not None
    assert "counts as given on 2024-04-01" in " ".join(entry.due.steps)


def test_a_notice_that_was_sent_counts_later() -> None:
    text = (
        "Notices are deemed given five (5) days after mailing by certified mail. "
        "Cure within 30 days after written notice of the breach."
    )
    entry = timeline(text, {"written notice of the breach": date(2024, 1, 2)})[-1]
    assert entry.due is not None
    assert "five (5) days after mailing" in entry.due.doubts[0]
    received = text.replace("after written notice", "after receipt of notice")
    entry = timeline(received, {"receipt of notice of the breach": date(2024, 1, 2)})[-1]
    assert entry.certain


def test_the_last_day_of_a_restriction_is_not_moved() -> None:
    text = (
        "If the date for any action is not a Business Day, it is taken on the next Business Day. "
        "The Seller shall not compete for a period of one year from the Closing. "
        "The Seller shall report within one year from the Closing."
    )
    restriction, report = timeline(text, {"the Closing": date(2023, 4, 14)})
    assert (due(restriction), due(report)) == ("2024-04-14", "2024-04-15")


@pytest.mark.parametrize(
    ("text", "trigger"),
    [
        ("within 5 days after the end of each calendar quarter to adjust for refunds", "the end of each calendar quarter"),
        ("within 5 days after the end of each calendar quarter FCC shall report", "the end of each calendar quarter"),
        ("within 5 days after the Effective Date 10 Company shall", "the Effective Date"),
        ("within 5 days after the Termination Date less any credits", "the Termination Date"),
        ("within 5 days after completion of the Study. *** Portions omitted", "completion of the Study"),
        ("within 5 days after receipt of the objection and notify the results", "receipt of the objection"),
        ("within 5 days after the termination of employment. e.Equity Award", "the termination of employment"),
        ("10 Business Days, or such longer period as the law requires, prior to the record date", "the record date"),
        ("commencing one year from the 1st day of May, 2006", "the 1st day of May, 2006"),
        ("written notice of the breach and at least sixty (60) days to cure it", "written notice of the breach"),
    ],
)  # fmt: skip
def test_where_the_event_ends(text: str, trigger: str) -> None:
    link = scan(text).periods[0].link
    assert link is not None
    assert link.trigger is not None
    assert text[slice(*link.trigger)] == trigger


@pytest.mark.parametrize("text", ["six month\nbeginning ,", "as soon as practicableafter ,"])
def test_nothing_after_the_cue(text: str) -> None:
    assert lexnext.extract(text, locale="en").document.text == text


def test_bare_brackets_and_states_of_affairs() -> None:
    (item,) = scan("within (30) days of receipt").periods
    assert item.quantity.count == 30
    assert not scan("immediately after the merger, holders have a majority").cues
    assert scan("immediately after the merger, the Buyer shall pay").cues


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("This Supply Agreement is entered into as of June 2, 2009 between A and B.", "date.agreement"),
        ("CREDIT AGREEMENT dated as of June 2, 2009 among", "date.agreement"),
        ("This Agreement shall become effective on June 2, 2009.", "date.effective"),
        ("Reference is made to that certain Lease dated as of June 2, 2009.", "date"),
    ],
)  # fmt: skip
def test_date_of_the_contract(text: str, kind: str) -> None:
    (found,) = lexnext.extract(text, locale="en", kinds={"date"}).extractions
    assert found.kind == kind


def test_the_date_hereof() -> None:
    text = (
        "This Agreement is made as of June 2, 2009. Deliver within 30 days after the date hereof."
    )
    entry = timeline(text)[-1]
    assert (due(entry), entry.certain) == ("2009-07-02", True)


def test_deadlines_link_to_the_date_they_start_from() -> None:
    text = (
        f"{EFFECTIVE}Deliver within 10 days after the Effective Date. Pay within 5 days after "
        "March 2, 2020. Report within 5 days after the Closing."
    )
    result = lexnext.extract(text, locale="en", kinds={"deadline", "date"})
    by_id = {found.id: found for found in result.extractions}
    links = {
        by_id[link.source_id].text: by_id[link.target_id].text
        for link in result.relations
        if link.kind == "anchored_to"
    }
    assert links == {
        "10 days after the Effective Date": "January 9, 2020",
        "5 days after March 2, 2020": "March 2, 2020",
    }


def test_measuring_periods_are_not_deadlines() -> None:
    text = "capped at the fees paid in the twelve (12) months preceding the claim"
    kinds = {found.kind for found in lexnext.extract(text, locale="en").extractions}
    assert "period.lookback" in kinds
    assert "deadline" not in kinds


@pytest.mark.parametrize(
    ("definition", "calendars", "note"),
    [
        ("a day on which banks in California are open", ("US-FED",), "only one state"),
        ("any day on which the Lender is open", ("WEEKENDS",), "no built-in holiday calendar"),
        ("a day other than a public holiday in Moscow (Russia); New York (USA) and Nicosia", ("US-NY",), "Moscow"),
    ],
)  # fmt: skip
def test_definitions_say_what_is_left_out(
    definition: str, calendars: tuple[str, ...], note: str
) -> None:
    text = f'"Business Day" means {definition}.'
    (found,) = lexnext.extract(text, locale="en", kinds={"calendar.business_day"}).extractions
    assert isinstance(found.value, BusinessDayValue)
    assert found.value.calendars == calendars
    assert note in " ".join(found.value.notes)


def test_a_definition_after_its_words() -> None:
    text = 'On each business day that the New York Stock Exchange is open ("Business Day"), we act.'
    found = scan(text)
    (rule,) = read_contract_time(text, found.dates).business_days
    assert rule.calendars == ("US-NYSE",)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("within 5 days after the Closing", "event_date"),
        ("within 5 days after the Closing of the window sale", "event_date"),
        ("within 5 days after the Closing Statement is approved", "event_date"),
        ("within 48 hours after the Closing", "event_time"),
        ("respond within ten days", "event_unnamed"),
        ("within 5 days after the end of each calendar month", "window"),
        ("within 5 days after the later of the Closing and the Launch", "choice"),
        ("within [__] days after the Closing", "blank"),
        ("within two years and 30 days after the Closing", "uncountable"),
        ("within 5 days after June 1, 2026", None),
    ],
)
def test_missing_codes(text: str, code: str | None) -> None:
    events = {} if code == "event_date" else {"the Closing": date(2024, 1, 2)}
    entry = timeline(text, events)[0]
    assert entry.missing_code == code
    assert (entry.due is None) == (code is not None)


def test_missing_codes_ignore_the_words_of_the_contract() -> None:
    text = "The initial term is one year from the Launch window. Notify 5 days before the end of the initial term."
    assert timeline(text)[-1].missing_code == "event_date"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Dated 10 June 2009\n\nA LIMITED\n\nand\n\nB LIMITED\n", "date.agreement"),
        ("A LIMITED   Dated: 10 June 2009\n\nCONTENTS", "date.agreement"),
        ("ALPHA PLC\n10 June 2009\nDear Sirs", "date.agreement"),
        ("THIS AGREEMENT is dated 10 June 2009", "date.agreement"),
        ("THIS DEED is made on 10 June, 2009 BETWEEN", "date.agreement"),
        ("This Agreement is made on the 10th day of June, 2009 between", "date.agreement"),
        ("THIS AGREEMENT is made June 10th, 2009 by", "date.agreement"),
        (
            "THIS SUPPLY AGREEMENT (this “Agreement”), dated as of June 10, 2009 is",
            "date.agreement",
        ),
        ("This Agreement is effective as from the 10th day of June, 2009", "date.effective"),
        ("words defined in the Base Indenture dated as of June 10, 2009", "date"),
        ("Disclosure Schedules to Credit Agreement, dated as of June 10, 2009", "date"),
        ("a warrant in connection with the Credit Agreement, dated as of June 10, 2009", "date"),
        ("This Amendment No. 2 to the Supply Agreement dated as of June 10, 2009", "date"),
        ("The Trust entered into a Policy Agreement, dated as of June 10, 2009", "date"),
        (
            "CONTENTS\n" + "1 Interest\n" * 400 + "THIS AGREEMENT is dated 10 June 2009\nPARTIES",
            "date.agreement",
        ),
        ("Amended and Restated Effective June 10, 2009", "date.effective"),
        ("This refers to a senior secured promissory note, dated June 10, 2009", "date"),
        ("6/10/2009\nSome heading", "date"),
    ],
)
def test_own_date_and_dates_of_other_papers(text: str, kind: str) -> None:
    kinds = [e.kind for e in lexnext.extract(text, locale="en", kinds={"date"}).extractions]
    assert [k for k in kinds if k != "date.signature"] == [kind]


def test_made_on_date_is_the_date_hereof() -> None:
    text = "THIS DEED is made on 10 June 2009. The Buyer shall pay within 5 days after the date hereof."
    (entry,) = timeline(text)
    assert due(entry) == "2009-06-15"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Buyer shall pay by 1 May 2026.", "2026-05-01"),
        ("The Buyer shall pay by the 1st May 2026.", "2026-05-01"),
        ("The Buyer shall pay within (5) days of 1 May 2026.", "2026-05-06"),
        ("The Buyer shall pay within ( 30 ) days of 1 May 2026.", "2026-05-31"),
        ("The Buyer shall pay before 1 May 2026.", "2026-04-30"),
        ("The Buyer shall give notice 30 days before 1 May 2026.", "2026-04-01"),
    ],
)
def test_month_of_may_and_before(text: str, expected: str) -> None:
    (entry,) = timeline(text)
    assert due(entry) == expected


def test_before_without_a_duty_is_no_deadline() -> None:
    assert not timeline("Costs incurred before 1 May 2026 are excluded.")


@pytest.mark.parametrize(
    ("text", "trigger"),
    [
        (
            "Reply within 5 days after receipt of any notice of audit and Seller shall reply.",
            "receipt of any notice of audit",
        ),
        ("Pay promptly after such change such Party shall pay.", "such change"),
        (
            "Pay within 5 days before its proposed release and that the contents are true.",
            "its proposed release",
        ),
        ("Orders sent by 3:00 p.m. Eastern Time are considered late.", "3:00 p.m. Eastern Time"),
        ("Pay within 5 days after the day sent d. Severability. This", "the day sent"),
        (
            "Pay within 5 days after Buyer shall have paid the price.",
            "Buyer shall have paid the price",
        ),
        ("Notice must be given before 5:00pm on a Working Day.", "5:00pm on a Working Day"),
        (
            "It ends one year from the time the issue is raised by a Party shall be settled by a judge.",
            "the time the issue is raised by a Party",
        ),
        (
            "Buyer agrees that within six months of the effective date of this agreement it will take steps.",
            "the effective date of this agreement",
        ),
        ("Report 30 days after end of quarter 3.2 Payment terms are net.", "end of quarter"),
        (
            "Pay 30 days after receipt of invoice 4 EXCLUSIVITY COPYRIGHT 4.1 All",
            "receipt of invoice",
        ),
        (
            "Pay 30 days after the notice under Section 3.2 Payment is sent.",
            "the notice under Section 3.2 Payment is sent",
        ),
        ("Pay within 30 days from the date hereof Buyer shall send it.", "the date hereof"),
        ("The Borrower shall repay the Loan by the Drawdown Date.", "the Drawdown Date"),
    ],
)
def test_events_end_with_their_own_statement(text: str, trigger: str) -> None:
    found = scan(text)
    links = [item.link for item in (*found.periods, *found.cues) if item.link]
    assert [text[slice(*link.trigger)] for link in links if link.trigger] == [trigger]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("April. 1st 2019", date(2019, 4, 1)),
        ("dated -9-21-2023", date(2023, 9, 21)),
        ("the 1  st day of June 2024", date(2024, 6, 1)),
    ],
)
def test_badly_scanned_dates(text: str, value: date) -> None:
    (mention,) = scan(text).dates
    assert mention.value
    assert (mention.value.year, mention.value.month, mention.value.day) == (
        value.year,
        value.month,
        value.day,
    )


def test_filing_footers_are_not_contract_dates() -> None:
    assert not scan("Source: ALPHA CORP, 10-K, 3/30/2020").dates


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'This Agreement is made as of June 2, 2009 (the "Effective Date") by A.',
            [("date.agreement", "June 2, 2009", True)],
        ),
        (
            "THIS DEED is made on 2 June 2009.\n\nThis Deed shall come into effect on 1 July 2009.",
            [("date.agreement", "2 June 2009", None), ("date.effective", "1 July 2009", None)],
        ),
        (
            "This Agreement is dated 2 June 2009. The term of this Agreement shall be one (1) year, "
            "commencing July 1, 2009 and ending on June 30, 2010.",
            [
                ("date.agreement", "2 June 2009", None),
                ("date.effective", "July 1, 2009", None),
                ("date", "June 30, 2010", None),
            ],
        ),
        (
            'This Amendment to the Supply and Service Agreement dated April 1, 2007 (the "Agreement") '
            "is made this 2 day of June 2009.",
            [("date", "April 1, 2007", None), ("date.agreement", "2 day of June 2009", None)],
        ),
        (
            "A. Letter No 1\n\nBrussels, 17 November 2004\n\nSir,\n\nI have the honour",
            [
                ("date.agreement", "17 November 2004", None),
                ("date.signature", "17 November 2004", None),
            ],
        ),
        (
            "This Agreement shall become effective on June 2, 2009.",
            [("date.effective", "June 2, 2009", None)],
        ),
    ],
)
def test_made_and_in_effect(text: str, expected: list[tuple[str, str, bool | None]]) -> None:
    found = [
        (e.kind, text[e.start : e.end], dict(e.attributes).get("effective"))
        for e in lexnext.extract(text, extractors=["deadlines.time"], locale="en").extractions
        if e.kind.startswith("date")
    ]
    assert found == expected


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ('"Commencement Date" means June 2, 2009.', "date.effective"),
        ('"EFFECTIVE DATE" means 12:01 a.m. Eastern Time on June 2, 2009.', "date.effective"),
        ("It shall be effective on 2 June 2009 and last for two years.", "date.effective"),
        ("Contract start: June 2, 2009\n", "date.effective"),
        ("The parties hereby execute this Agreement as of June 2, 2009.", "date.agreement"),
        ('between A and B ("Distributor") this 2nd day of June, 2009.', "date.agreement"),
    ],
)
def test_more_ways_to_date_a_contract(text: str, kind: str) -> None:
    (found,) = lexnext.extract(text, locale="en", kinds={kind}).of_kind(kind)
    assert found.value == lexnext.DateValue(2009, 6, 2)


def test_last_signature_dates_a_contract_with_no_other_date() -> None:
    text = (
        "The parties agree to the terms above.\n\n"
        "By: /s/ Ann Alder\nDate: June 2, 2009\n\nBy: /s/ Bob Birch\nDate: June 9, 2009\n"
    )
    (found,) = lexnext.extract(text, locale="en", kinds={"date.agreement"}).of_kind(
        "date.agreement"
    )
    assert found.value == lexnext.DateValue(2009, 6, 9)
    assert found.attribute("signed") is True


@pytest.mark.parametrize(
    "words",
    [
        "This Agreement shall be effective from the date first above written.",
        "This Agreement becomes effective upon execution.",
    ],
)
def test_contract_that_starts_when_it_is_made(words: str) -> None:
    text = f"THIS AGREEMENT is made on June 2, 2009 between A and B.\n\n{words}"
    (found,) = lexnext.extract(text, locale="en", kinds={"date.agreement"}).of_kind(
        "date.agreement"
    )
    assert found.attribute("effective") is True
