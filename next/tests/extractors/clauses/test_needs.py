# SPDX-License-Identifier: MIT
# ruff: noqa: E501  # one invented clause a line
"""One shared word gives a clause no type. All clauses are invented."""

import pytest

from lexnext import extract
from lexnext.extractors.clauses.needs import NEEDS, may_be, names_itself
from lexnext.extractors.clauses.taxonomy import TYPES
from tests.clock import check_growth

CONTRACT = """This Agreement is made on 4 May 2026 between Alder Ltd and Birch Ltd.

1. Purpose
The parties shall work together on the Project.

2. {}
{}

3. Tea
Tea is served at noon in the hall."""


def _types(title: str, words: str) -> set[str]:
    found = extract(CONTRACT.format(title, words), locale="en", extractors=["clauses.linear"])
    return {x.kind for x in found if getattr(x.value, "number", None) == "2"}


@pytest.mark.parametrize(
    ("title", "words"),
    [
        (
            "Reporting Pay",
            "An employee who reports for work and is sent home shall be paid for four hours.",
        ),
        ("Library Deposit", "Two copies of the thesis are placed on deposit in the library."),
        ("Disability", "An employee with a disability may ask for a change in duties."),
        (
            "Union Security",
            "All employees shall become members of the Union within 30 days and remain members as a condition of employment.",
        ),
        (
            "Lockers",
            "The Employer shall provide a locker with a lock for each employee to deliver safe storage of clothing.",
        ),
        (
            "Bulletin Boards",
            "The Union may use the bulletin boards for notices of meetings and social events.",
        ),
        (
            "Uniforms",
            "The Employer shall supply two uniforms each year and replace those that are worn out.",
        ),
        (
            "Mining Plan",
            "The Holder shall submit a mining plan to the Minister before the start of production.",
        ),
        (
            "Local Employment",
            "The Company shall give preference to citizens of the country when it hires staff.",
        ),
        (
            "Closing of the Mine",
            "The Holder shall close the mine and restore the land in line with the closure plan.",
        ),
        (
            "Change of Shift",
            "An employee who needs a change of shift shall ask the supervisor three days before.",
        ),
        (
            "Meal Periods",
            "Each employee shall have a meal break of thirty minutes near the middle of the shift.",
        ),
        ("Steward Release", "A steward shall be released from work to attend grievance meetings."),
        ("Registration", "Members register at the front desk and receive a card when registered."),
        ("Water Rights", "The Company may use water from the river in the area shown on the map."),
        (
            "Cancelled Flights",
            "If we cancel your flight you may choose another flight or your money back.",
        ),
        (
            "Baggage",
            "You may carry one bag of up to 8 kilos and must keep keys and medicine in it.",
        ),
        ("Probation", "New employees are on probation for ninety working days."),
        (
            "Job Posting",
            "A vacancy shall be posted for seven days and employees may apply for the job in writing.",
        ),
        (
            "Settlement Website",
            "The Administrator shall set up a website where Class Members can find the claim form.",
        ),
        (
            "Objections",
            "A Class Member who objects shall write to the Court before the objection date.",
        ),
        (
            "Exercise Classes",
            "Members may exercise in the gym at any time and take an option on extra classes.",
        ),
        ("Conversion", "Temporary jobs may convert to permanent jobs after one year of service."),
        (
            "Procurement",
            "Goods and works shall be bought by open bidding under the rules of the Bank.",
        ),
        (
            "Disbursement",
            "The Borrower may withdraw the loan in parts by sending a request to the Bank.",
        ),
        ("Control of Dogs", "A person in control of a dog must change its lead at the gate."),
        ("Training", "The Company shall train at least ten apprentices each year."),
        ("Default Language", "The default language of the website is English."),
        ("Interest Groups", "Interest groups of staff may meet in the hall."),
        ("Lay-off", "Employees shall be laid off in reverse order of seniority."),
        ("Notice Board", "A notice shall be put on the board near the gate."),
    ],
)
def test_one_shared_word_gives_no_type(title: str, words: str) -> None:
    assert _types(title, words) == {"clause.unknown"}


@pytest.mark.parametrize(
    ("kind", "title", "words"),
    [
        (
            "change_of_control",
            "Change of Control",
            "If a change of control of the Supplier occurs through a merger or a sale of its shares, the Buyer may terminate this Agreement.",
        ),
        (
            "interest",
            "Interest",
            "Interest shall accrue on any overdue amount at a rate of five percent per annum until it is paid.",
        ),
        (
            "events_of_default",
            "Events of Default",
            "Each of the following is an Event of Default: failure to pay when due, insolvency, or breach of any covenant.",
        ),
        (
            "death_disability",
            "Death or Disability",
            "The Executive's employment terminates upon the death or total disability of the Executive.",
        ),
    ],
)
def test_the_real_clause_keeps_its_type(kind: str, title: str, words: str) -> None:
    assert f"clause.{kind}" in _types(title, words)
    assert may_be(kind, words, 0, len(words), None)


@pytest.mark.parametrize(
    ("kind", "title", "words"),
    [
        ("interest", "Interest", "Where a sum must be paid back, interest will apply."),
        (
            "publicity",
            "Grant rules",
            "Any publicity given to the works must make reference to the part that the Ministry played in funding them.",
        ),
        (
            "effectiveness",
            "Duration",
            "This Agreement shall be effective from 1 May 2026 (the Commencement Date).",
        ),
    ],
)
def test_a_clause_that_names_its_subject_keeps_its_type(kind: str, title: str, words: str) -> None:
    assert f"clause.{kind}" in _types(title, words)


@pytest.mark.parametrize(
    ("kind", "words", "named"),
    [
        (
            "setoff",
            "All debts of one class shall be mutual debts and shall be offset, and only the balance is paid.",
            True,
        ),
        ("setoff", "The printer uses offset plates.", False),
        ("change_control", "6. Revisions and changes to the Allowance", True),
        ("change_control", "A worker who changes a shift tells the foreman.", False),
        (
            "security_deposit",
            "The landlord may not ask for a tenancy deposit of more than one month's rent.",
            True,
        ),
        ("notices", "Notices shall be in writing.", False),
        ("fees", "A visitor who fees a guide is welcome.", False),
        ("fees", "The Tenant pays no regard to prices.", False),
        ("duties", "2. Duties of the processor", True),
        ("data_protection", "Categories of data: names and order history.", True),
        (
            "interest",
            "10. All interest and other gains earned on the deposit go to the Tenant.",
            True,
        ),
        ("interest", "Interest groups of staff may meet in the hall.", False),
    ],
)
def test_what_names_a_subject(kind: str, words: str, named: bool) -> None:
    assert names_itself(kind, words, 0, len(words)) is named


@pytest.mark.parametrize("words", ["must not exceed", "are capped at", "will be"])
@pytest.mark.parametrize(
    ("subject", "kind"), [("Fees", "fees"), ("Prices", "fees"), ("Rent", "rent")]
)
def test_a_limit_on_a_price_is_about_the_price(subject: str, kind: str, words: str) -> None:
    clause = f"The {subject} {words} 900 dollars in any year."
    assert names_itself(kind, f"3.3 {clause}", 0, len(clause) + 4)
    assert f"clause.{kind}" in _types("Money", clause)


def test_the_words_needed() -> None:
    assert set(NEEDS) <= set(TYPES)
    text = "The default language of the website is English."
    assert not may_be("events_of_default", text, 0, len(text), None)
    assert may_be("events_of_default", text, 0, len(text), "Events of Default")
    assert may_be("notices", text, 0, len(text), None)  # a type without a list


@pytest.mark.parametrize(
    "unit", ["default ", "option ", "sale ", "disability ", "a ", " ", "long term "]
)
def test_time_grows_with_the_text(unit: str) -> None:
    def run(text: str) -> None:
        for kind in NEEDS:
            may_be(kind, text, 0, len(text), None)
        for kind in TYPES:
            names_itself(kind, text, 0, len(text))

    check_growth(run, lambda size: unit * (size // len(unit)), 30_000, repr(unit))
