# SPDX-License-Identifier: MIT
# contracts use curly quotes
"""What the key facts extractor reads from contracts. All of the text is invented."""

from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pytest

from lexnext import (
    DateValue,
    DurationValue,
    Extraction,
    ExtractionResult,
    Registry,
    extract,
)
from lexnext.core.api import load_plugins
from lexnext.extractors.keyfacts import (
    AssignmentValue,
    AuditValue,
    ChangeOfControlValue,
    EndValue,
    ExclusivityValue,
    FirstRefusalValue,
    InsuranceValue,
    KeyFactsExtractor,
    LawValue,
    LiabilityExclusion,
    NoChallengeValue,
    NonCompeteValue,
    NonSolicitValue,
    OwnershipValue,
    RenewalValue,
    TerminationValue,
)
from lexnext.extractors.keyfacts.term import Times, read_end
from lexnext.testing import _HOSTILE, check_extractor, check_fragments, engine_for
from tests.clock import check_growth

CONTRACT = """EXHIBIT 10.4

ALDER SOFTWARE SUPPLY AGREEMENT

This Software Supply Agreement (this "Agreement") is entered into as of March 1, 2020 (the
"Effective Date") between Alder Limited and Birch Inc.

8. TERM

8.1 The initial term of this Agreement shall commence on the Effective Date and continue for a
period of three (3) years, unless sooner terminated under Section 9.

8.2 Thereafter this Agreement shall automatically renew for successive one (1) year periods unless
either party gives written notice of non-renewal at least ninety (90) days before the end of the
then-current term.

12. This Agreement is governed by the laws of the State of New York, without regard to the conflict
of laws rules of Delaware.
"""
KINDS = {
    "contract.title",
    "contract.law",
    "contract.end",
    "contract.renewal",
    "contract.renewal_notice",
}


def years(count: int) -> DurationValue:
    return DurationValue(Decimal(count), "year")


def days(count: int) -> DurationValue:
    return DurationValue(Decimal(count), "day")


def find(text: str, kind: str) -> list[Extraction[Any]]:
    return list(extract(text, locale="en", kinds={kind}).of_kind(kind))


def one(text: str, kind: str) -> Extraction[Any]:
    (only,) = find(text, kind)
    return only


def test_whole_contract() -> None:
    found = {e.kind: e for e in extract(CONTRACT, locale="en", kinds=KINDS)}
    assert found.keys() == KINDS
    assert found["contract.title"].text == "SOFTWARE SUPPLY AGREEMENT"
    assert found["contract.law"].value == LawValue("New York", "US-NY")
    end = found["contract.end"]
    assert end.value == EndValue("date", DateValue(2023, 2, 28), years(3), DateValue(2020, 3, 1))
    assert end.attribute("worked_out") is True
    assert "anniversary" in str(end.attribute("doubt"))
    assert end.text.startswith("The initial term") or end.text.startswith("8.1")
    assert found["contract.renewal"].value == RenewalValue("automatic", years(1), repeats=True)
    notice = found["contract.renewal_notice"]
    assert notice.value == days(90)
    assert notice.attribute("last_day") == "2022-11-30"


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("MASTER SERVICES AGREEMENT\n\nThis Agreement is made today.", "MASTER SERVICES AGREEMENT"),
        ("Distribution Agreement\n\nThis Agreement is made today.", "Distribution Agreement"),
        ("AMENDMENT NO. 2\n\nThis Amendment is made today.", "AMENDMENT NO. 2"),
        (
            "Alder and Birch met.\n\nThis Joint Venture Agreement (the “JVA”) is made today.",
            "Joint Venture Agreement",
        ),
    ],
)
def test_title(text: str, title: str) -> None:
    assert one(text, "contract.title").text == title


def test_no_title() -> None:
    assert find("The goods are delivered. The agreement is signed later.", "contract.title") == []


@pytest.mark.parametrize(
    ("text", "law"),
    [
        (
            "This Agreement shall be construed in accordance with English law.",
            LawValue("English", "GB-ENG"),
        ),
        ("This Agreement is governed by the laws of [●].", LawValue(None)),
        (
            "This Agreement is governed by the laws of the Republic of Freedonia.",
            LawValue("Freedonia"),
        ),
    ],
)
def test_law(text: str, law: LawValue) -> None:
    assert one(text, "contract.law").value == law


def test_law_of_a_company_is_not_the_contracts() -> None:
    text = "The parties agree that Alder is a corporation organized under the laws of Nevada."
    assert find(text, "contract.law") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "This Agreement shall remain in force until December 31, 2024.",
            EndValue("date", DateValue(2024, 12, 31)),
        ),
        ("Expiration Date: 31 May 2021", EndValue("date", DateValue(2021, 5, 31))),
        (
            "This Agreement shall continue in effect until terminated by either party.",
            EndValue("open"),
        ),
        (
            "The term of this Agreement shall be five (5) years from the opening of the Site.",
            EndValue("length", length=years(5)),
        ),
        (
            "This Agreement shall commence on May 1, 2020 and end on the second "
            "(2nd) anniversary of that date.",
            EndValue("date", DateValue(2022, 5, 1), years(2), DateValue(2020, 5, 1)),
        ),
        ("This Agreement shall expire upon completion of the Project.", EndValue("event")),
        (
            "This Amendment shall terminate automatically upon the end of the Supply Contract.",
            EndValue("event"),
        ),
        ("This Agreement shall be terminated upon the completion of the Works.", EndValue("event")),
        (
            "Once Birch has received the last shipment, this Agreement is no longer in force.",
            EndValue("event"),
        ),
        (
            "This Agreement shall remain in force through the end of the Purchase Term, "
            "or until earlier terminated.",
            EndValue("event"),
        ),
        (
            "This Agreement shall remain effective unless terminated under Article 6.",
            EndValue("open"),
        ),
        ("The rights under this Agreement shall continue in perpetuity.", EndValue("open")),
        (
            "The Landlord leases the Premises to the Tenant for a term of five (5) years, "
            "commencing on August 1, 2021, and ending on July 31, 2026.",
            EndValue("date", DateValue(2026, 7, 31)),
        ),
        (
            "This Sublease shall expire at 11:59 p.m. on March 30, 2024.",
            EndValue("date", DateValue(2024, 3, 30)),
        ),
        (
            "The Term commenced on July 1, 2021 and ends on June 30, 2024.",
            EndValue("date", DateValue(2024, 6, 30)),
        ),
        (
            "Your employment shall commence on the date of the Closing and shall continue "
            "for a period of three (3) years.",
            EndValue("length", length=years(3)),
        ),
    ],
)
def test_end(text: str, value: EndValue) -> None:
    assert one(text, "contract.end").value == value


@pytest.mark.parametrize(
    "text",
    [
        "The duties in Section 5 survive for two (2) years after the expiration of this Agreement.",
        "The insurance policy shall remain in force until December 31, 2024.",
        "This Agreement shall terminate if the closing has not taken place by May 1, 2024.",
        "Invoices are payable within thirty (30) days during the term of this Agreement.",
        "The Warrants shall be the same, except that the expiration date shall be June 30, 2025.",
        "The Support Agreement shall be amended to provide that the Court shall have entered "
        "the Order no later than October 13, 2022.",
        "This Agreement shall be terminated upon written notice.",
        "This Agreement shall terminate automatically upon the Executive's death.",
        "All obligations are due and payable in full on December 31, 2025.",
    ],
)
def test_not_the_end(text: str) -> None:
    assert find(text, "contract.end") == []


@pytest.mark.parametrize(
    "aside",
    [
        " (as renewed last year by both of the original signatories)",
        " (including the Annex) (other than the licence under section 8),",
        ", unless previously terminated by an order of the court,",
        "\t(called the Services Agreement in the annexes)\u00a0",
        ", subject to the consent of both parties in accordance with clause 10,",
    ],
)
def test_end_after_a_qualification(aside: str) -> None:
    text = f"This Agreement{aside} shall expire on 30 April 2028."
    assert one(text, "contract.end").value == EndValue("date", DateValue(2028, 4, 30))


def test_qualifications_before_an_unrelated_verb_leave_the_end_open() -> None:
    aside = (
        " (including the plans, staffing schedule, delivery schedule, specifications,"
        " order confirmations, price list and signed annexes)"
    )
    text = f"This Agreement{aside} records the work carried out until 30 April 2028."
    assert not find(text, "contract.end")


def test_end_reader_accepts_line_breaks_inside_one_supplied_sentence() -> None:
    text = (
        "This Agreement\r\n\t(called the Services Agreement in the annexes)"
        "\u00a0shall expire upon completion of the Project."
    )
    end = read_end(text, 0, len(text), Times([], []))
    assert end is not None
    assert end.value == EndValue("event")


MADE = "This Agreement is made on 1 March 2021 between Alder Ltd and Birch Ltd.\n\n"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "This MOU shall remain in effect until May 13, 2027.",
            EndValue("date", DateValue(2027, 5, 13)),
        ),
        ("This MOU shall remain in effect until cancelled by either side.", EndValue("open")),
        (
            "This MOU shall continue, with any changes, unless it is terminated under clause 30.",
            EndValue("open"),
        ),
        (
            "Alder leases the premises to Birch, commencing on August 1, 2021, and ending on "
            "July 31, 2026.",
            EndValue("date", DateValue(2026, 7, 31)),
        ),
        (
            "This Agreement shall terminate on the earlier of the closing and April 30, 2023.",
            EndValue("date", DateValue(2023, 4, 30)),
        ),
        (
            "The term of the Lease is hereby extended through November 15, 2024.",
            EndValue("date", DateValue(2024, 11, 15)),
        ),
        (
            "All obligations of the Company contained herein shall continue during the period "
            "that the Director serves the Company.",
            EndValue("event"),
        ),
        (
            "This Agreement will be automatically terminated in the event that no closing occurs.",
            EndValue("event"),
        ),
        ("This Agreement shall expire on ____________.", EndValue("blank")),
        (
            "The term of this Agreement is one (1) year, unless ended earlier as set forth herein "
            "or in accordance with the terms of the Main Agreement.",
            EndValue("date", DateValue(2022, 2, 28), years(1), DateValue(2021, 3, 1)),
        ),
    ],
)
def test_more_ways_to_end(text: str, value: EndValue) -> None:
    assert one(MADE + text, "contract.end").value == value


@pytest.mark.parametrize(
    "text",
    [
        "The plan will describe the services to be given until the work is complete.",
        "Birch may elect for the Term to be extended to December 31, 2024.",
        "The shares vest if earnings are positive in the period beginning January 1, 2021, "
        "and ending December 31, 2023.",
        "This Agreement shall be terminated in the event that a party is in breach.",
        "Sections 11 and 18 of the Management Agreement shall survive indefinitely.",
    ],
)
def test_no_end_of_this_contract(text: str) -> None:
    assert find(MADE + text, "contract.end") == []


def test_a_day_that_is_the_start_is_not_the_end() -> None:
    text = (
        "The term of this Lease will be five (5) years commencing on the date of the permit but "
        "no later than June 1, 2024 (“Commencement Date”)."
    )
    assert one(MADE + text, "contract.end").value.date != DateValue(2024, 6, 1)


def test_an_end_told_in_a_recital_loses_to_a_later_one() -> None:
    old = "\n\nWHEREAS, the term of the Lease shall expire on 30 June 2021."
    new = "\n\nThe term of the Lease shall end on 31 May 2024."
    assert one(MADE + old, "contract.end").value.date == DateValue(2021, 6, 30)
    assert one(MADE + old + new, "contract.end").value.date == DateValue(2024, 5, 31)


def test_a_loan_ends_when_it_falls_due() -> None:
    text = (
        "PROMISSORY NOTE\n\nThe Borrower owes this Note to the Lender under the Loan Agreement."
        "\n\nAll obligations are due and payable in full on December 31, 2025."
    )
    assert one(text, "contract.end").value == EndValue("date", DateValue(2025, 12, 31))


def test_the_start_can_be_the_date_above() -> None:
    text = (
        "This Agreement is made on 1 March 2021 between Alder Ltd and Birch Ltd.\n\n"
        "The term of this Agreement shall commence on the first date set forth above, "
        "and last for one (1) year."
    )
    assert one(text, "contract.end").value.start == DateValue(2021, 3, 1)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Alder may, at its option, renew this Agreement for one more term of two (2) years.",
            ("optional", years(2)),
        ),
        (
            "This Agreement may be extended by mutual written agreement of the parties.",
            ("agreed", None),
        ),
        ("The Term may be extended with the unanimous consent of all members.", ("agreed", None)),
        ("This Agreement shall not be renewed.", ("none", None)),
        (
            "The Term may be automatically extended for further periods of one (1) year, if "
            "neither party objects.",
            ("automatic", years(1)),
        ),
        (
            "The Buyer shall have the option of renewing this Agreement for one (1) year.",
            ("optional", years(1)),
        ),
        (
            "This Agreement ends in May, subject to any extension of the Term agreed in writing "
            "by the parties.",
            ("agreed", None),
        ),
    ],
)
def test_renewal(text: str, value: tuple[str, DurationValue | None]) -> None:
    found = one(text, "contract.renewal").value
    assert isinstance(found, RenewalValue)
    assert (found.how, found.length) == value


@pytest.mark.parametrize(
    "text",
    [
        "Alder shall renew the insurance policy required by this Agreement each year.",
        "WHEREAS, the Agreement may be extended if counsel agrees in writing;",
        "It is an Event of Default if Birch, having the option to renew this Lease, pays late.",
    ],
)
def test_other_things_that_renew(text: str) -> None:
    assert find(text, "contract.renewal") == []


def test_last_day_to_ask_for_a_renewal() -> None:
    text = (
        "This Lease ends on July 31, 2025. The Tenant may renew this Lease for one (1) year. "
        "The Tenant shall exercise the renewal option no later than nine (9) months prior to "
        "the expiration of the initial term."
    )
    notice = one(text, "contract.renewal_notice")
    assert notice.attribute("last_day_to_renew") == "2024-10-31"
    assert notice.attribute("last_day") is None


def test_notice_to_end_at_any_time_is_not_a_renewal_notice() -> None:
    text = (
        "This Agreement renews automatically for one (1) year terms, but either party may "
        "terminate it for any reason upon thirty (30) days' notice."
    )
    assert find(text, "contract.renewal")
    assert find(text, "contract.renewal_notice") == []


@pytest.mark.parametrize(
    "window",
    [
        "In the period beginning thirty (30) days prior to the end of the term, Birch may renew "
        "this Agreement.",
        "Birch may renew this Agreement by notice given no earlier than ninety (90) days before "
        "the end of the term.",
    ],
)
def test_the_first_day_to_ask_is_not_the_last(window: str) -> None:
    assert find(window, "contract.renewal")
    assert find(window, "contract.renewal_notice") == []


@pytest.mark.parametrize(
    "window",
    [
        "not more than ninety (90) days and not less than thirty (30) days",
        "not less than thirty (30) nor more than ninety (90) days",
        "not less than thirty (30) days nor more than ninety (90) days",
    ],
)
def test_both_ends_of_the_time_to_ask(window: str) -> None:
    text = f"Birch may renew this Agreement by notice given {window} before the end of the term."
    assert one(text, "contract.renewal_notice").value == days(30)


def test_only_what_is_asked_for() -> None:
    assert {e.kind for e in extract(CONTRACT, locale="en", kinds={"contract.law"})} == {
        "contract.law"
    }


def _needs(registry: Registry) -> None:
    load_plugins(registry, skip={"extractors.keyfacts"})
    registry.add_value("keyfacts.law", LawValue)
    registry.add_value("keyfacts.end", EndValue)
    registry.add_value("keyfacts.renewal", RenewalValue)
    registry.add_value("keyfacts.assignment", AssignmentValue)
    registry.add_value("keyfacts.termination", TerminationValue)
    registry.add_value("keyfacts.exclusion", LiabilityExclusion)
    registry.add_value("keyfacts.exclusivity", ExclusivityValue)
    registry.add_value("keyfacts.non_compete", NonCompeteValue)
    registry.add_value("keyfacts.audit", AuditValue)
    registry.add_value("keyfacts.insurance", InsuranceValue)
    registry.add_value("keyfacts.ownership", OwnershipValue)
    registry.add_value("keyfacts.first_refusal", FirstRefusalValue)
    registry.add_value("keyfacts.non_solicit", NonSolicitValue)
    registry.add_value("keyfacts.change_of_control", ChangeOfControlValue)
    registry.add_value("keyfacts.no_challenge", NoChallengeValue)


def test_plugin_rules() -> None:
    check_extractor(KeyFactsExtractor(), [CONTRACT, ""], "en", setup=_needs)
    check_fragments(KeyFactsExtractor(), [CONTRACT], locale="en", setup=_needs, cuts=60)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Neither party may assign this Agreement without the written consent of the other.",
            AssignmentValue("consent", "both"),
        ),
        (
            "Alder may assign its rights and obligations under this Agreement without the consent "
            "of Birch.",
            AssignmentValue("free", "one"),
        ),
        (
            "This Agreement may be assigned without Birch's consent by Alder in a merger.",
            AssignmentValue("free", "one", "allowed"),
        ),
        ("This Agreement may not be assigned.", AssignmentValue("barred", "both")),
        ("This Agreement may not be assigned by Birch.", AssignmentValue("barred", "one")),
        (
            "Neither party may assign this Agreement without the other party's consent, except to "
            "its successor in a merger.",
            AssignmentValue("consent", "both", "allowed"),
        ),
    ],
)
def test_assignment(text: str, value: AssignmentValue) -> None:
    assert one(text, "contract.assignment").value == value


@pytest.mark.parametrize(
    "text",
    [
        "Terms have the meanings assigned to them in this Agreement.",
        "Either party may end this Agreement if the other makes an assignment for the benefit of "
        "creditors.",
        "Birch hereby assigns to Alder all its rights in the inventions.",
        "Alder grants a non-exclusive, non-transferable licence during the term of this Agreement.",
    ],
)
def test_not_an_assignment_rule(text: str) -> None:
    assert find(text, "contract.assignment") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Either party may terminate this Agreement at any time upon thirty (30) days' written "
            "notice.",
            TerminationValue("both", days(30)),
        ),
        ("Alder may terminate this Agreement for convenience.", TerminationValue("one")),
        (
            "This Agreement may be terminated by either party for any reason on 60 days' notice.",
            TerminationValue("both", days(60)),
        ),
    ],
)
def test_termination(text: str, value: TerminationValue) -> None:
    assert one(text, "contract.termination").value == value


@pytest.mark.parametrize(
    "text",
    [
        "Either party may terminate this Agreement upon thirty (30) days' notice if the other "
        "party breaches it.",
        "Upon termination of this Agreement for any reason, Birch shall return the goods.",
        "If Birch fails to pay, Alder may terminate this Agreement by giving 10 days' notice.",
    ],
)
def test_ending_for_a_reason(text: str) -> None:
    assert find(text, "contract.termination") == []


def test_exclusion_of_types_of_loss() -> None:
    found = one(
        "In no event shall either party be liable for indirect or consequential damages or lost "
        "profits.",
        "liability.exclusion",
    )
    assert found.value == LiabilityExclusion(("indirect", "consequential", "lost_profits"), "both")


@pytest.mark.parametrize(
    "text",
    [
        "Birch is liable for all damages, including consequential damages.",
        "No party may assign this Agreement to a direct or indirect subsidiary.",
        "Alder shall not be liable for delay in delivery of special equipment.",
    ],
)
def test_not_an_exclusion(text: str) -> None:
    assert find(text, "liability.exclusion") == []


@pytest.mark.parametrize(
    "text",
    [
        "Before the end of this Agreement, the parties will determine whether this Agreement will "
        "be renewed.",
        "Any records kept under this Agreement shall be extended the same protections.",
        "Automatic renewals of term-limited agreements",
    ],
)
def test_nothing_renews(text: str) -> None:
    assert find(text, "contract.renewal") == []


@pytest.mark.parametrize(
    ("text", "form"),
    [
        (
            "Alder hereby grants Birch an exclusive, non-transferable right and licence to sell "
            "the Products in the Territory.",
            "rights",
        ),
        ("Alder appoints Birch as its sole and exclusive distributor in Norway.", "rights"),
        ("The licence granted in Section 2 is exclusive within the Territory.", "rights"),
        ("Birch shall purchase all of its requirements for bottles from Alder.", "purchase"),
        ("Birch shall not order Products from any source other than Alder.", "purchase"),
        (
            "During the Term Alder shall not appoint any other distributor for the Products.",
            "others",
        ),
        ("Alder will supply the Product exclusively to Birch in the Territory.", "others"),
    ],
)
def test_exclusivity(text: str, form: str) -> None:
    [only] = find(text, "contract.exclusivity")
    assert only.value == ExclusivityValue(form)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "Alder grants Birch a non-exclusive licence to use the Marks during the Term.",
        "The courts of Norway shall have exclusive jurisdiction over any dispute.",
        "The remedies in this Section are cumulative and not exclusive of any other remedies.",
        "The Report is the exclusive property of Alder and shall be returned to it.",
        "Alder shall have the exclusive right to control the defence of the claim.",
        "Birch wishes to obtain the exclusive right to distribute the Products.",
        "ARTICLE 4 EXCLUSIVE LICENCE",
        "Birch shall not disclose Confidential Information to any third party.",
    ],
)
def test_not_exclusivity(text: str) -> None:
    assert find(text, "contract.exclusivity") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "During the Term and for a period of two (2) years thereafter, Birch shall not, "
            "directly or indirectly, engage in any business that competes with Alder.",
            NonCompeteValue("one", after_end=True, length=years(2)),
        ),
        (
            "During the Term, neither party shall sell any product that is competitive with the "
            "Products.",
            NonCompeteValue("both"),
        ),
        (
            "Birch agrees not to market or sell products substantially similar to the Products.",
            NonCompeteValue("one"),
        ),
        (
            "Birch's covenant not to compete shall continue for one year after the termination of "
            "this Agreement.",
            NonCompeteValue("one", after_end=True, length=years(1)),
        ),
    ],
)
def test_non_compete(text: str, value: NonCompeteValue) -> None:
    [ban] = find(text, "contract.non_compete")
    assert ban.value == value


@pytest.mark.parametrize(
    "text",
    [
        "Nothing in this Agreement shall prevent Alder from selling products that compete with "
        "the Products.",
        "Birch shall not disclose Confidential Information to a competitor of Alder.",
        "Alder shall not be required to match any competitive bid.",
        "Section 9 Non-Competition",
    ],
)
def test_not_a_non_compete(text: str) -> None:
    assert find(text, "contract.non_compete") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Upon thirty (30) days' prior written notice, and not more than once in any calendar "
            "year, Alder shall have the right to inspect the books and records of Birch.",
            AuditValue("one", ("records",), days(30), 1),
        ),
        (
            "Each party may audit the other party's compliance with this Agreement.",
            AuditValue("both"),
        ),
        (
            "Birch shall permit Alder's representatives to enter its premises and to inspect the "
            "facilities and records relating to the Products.",
            AuditValue("one", ("premises", "records")),
        ),
        (
            "Such accounts shall be open for inspection by Alder during normal business hours.",
            AuditValue("one", ("records",)),
        ),
    ],
)
def test_audit(text: str, value: AuditValue) -> None:
    [look] = find(text, "contract.audit")
    assert look.value == value


@pytest.mark.parametrize(
    "text",
    [
        "Birch shall inspect the Products within ten days after delivery.",
        "The audit committee shall meet twice a year.",
        "Birch has reviewed the books and records of Alder and is satisfied with them.",
        "Alder shall bear the cost of the audit.",
    ],
)
def test_not_an_audit_right(text: str) -> None:
    assert find(text, "contract.audit") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Each party shall maintain commercial general liability insurance and workers' "
            "compensation insurance during the Term.",
            InsuranceValue("both", ("general_liability", "workers_compensation")),
        ),
        (
            "Birch shall carry product liability insurance of at least $1,000,000 per occurrence "
            "and shall name Alder as an additional insured.",
            InsuranceValue("one", ("product_liability",), additional_insured=True),
        ),
        (
            "Such insurance policy shall provide for thirty days' notice of cancellation.",
            InsuranceValue("one"),
        ),
    ],
)
def test_insurance(text: str, value: InsuranceValue) -> None:
    [cover] = find(text, "contract.insurance")
    assert cover.value == value


@pytest.mark.parametrize(
    "text",
    [
        "Alder shall provide health insurance to the Executive.",
        "The deposits of the Bank are insured by the FDIC and will remain so.",
        "Birch shall be entitled to the insurance proceeds paid for the damaged goods.",
        "Alder complies with the Health Insurance Portability and Accountability Act.",
    ],
)
def test_not_a_duty_to_insure(text: str) -> None:
    assert find(text, "contract.insurance") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Birch hereby assigns to Alder all right, title and interest in the Inventions.",
            OwnershipValue("assigned", "one"),
        ),
        (
            "Birch shall assign to Alder all patents on improvements that it develops.",
            OwnershipValue("promised", "one"),
        ),
        (
            "The Deliverables shall be deemed works made for hire for Alder.",
            OwnershipValue("for_hire", "one"),
        ),
        (
            "All inventions made under this Agreement shall be the exclusive property of Alder.",
            OwnershipValue("owned", "one"),
        ),
        (
            "Inventions made by both teams shall be jointly owned by Alder and Birch.",
            OwnershipValue("owned", "both"),
        ),
    ],
)
def test_who_owns_what_is_made(text: str, value: OwnershipValue) -> None:
    [owner] = find(text, "contract.ip_ownership")
    assert owner.value == value


@pytest.mark.parametrize(
    "text",
    [
        "Nothing in this Agreement shall transfer to Birch any patent or trademark.",
        "Alder retains all rights in its trademarks.",
        "Birch shall not assign this Agreement or any licence of the software.",
        "The Services shall not be deemed a work for hire.",
        "Alder shall transfer the know-how to Birch in ten days.",
    ],
)
def test_nothing_changes_hands(text: str) -> None:
    assert find(text, "contract.ip_ownership") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Birch shall have a right of first refusal to buy the Shares, which it may use within "
            "thirty (30) days after the notice.",
            FirstRefusalValue("refusal", days(30)),
        ),
        (
            "Alder grants Birch a right of first negotiation for any new product.",
            FirstRefusalValue("negotiation"),
        ),
        (
            "Before Alder offers the territory to any third party, it shall offer it to Birch.",
            FirstRefusalValue("offer"),
        ),
        (
            "Alder shall offer Birch the first opportunity to sell any new product.",
            FirstRefusalValue("offer"),
        ),
        (
            "Birch shall have the right to match any offer that Alder receives.",
            FirstRefusalValue("match"),
        ),
    ],
)
def test_first_refusal(text: str, value: FirstRefusalValue) -> None:
    [right] = find(text, "contract.first_refusal")
    assert right.value == value


@pytest.mark.parametrize(
    "text",
    [
        "The Shares are free of any lien, option or right of first refusal.",
        "Alder shall have the first right, but not the obligation, to prosecute the patents.",
        "This Agreement supersedes all prior negotiations between the parties to it.",
        "Section 12 Right of First Refusal",
    ],
)
def test_no_first_refusal(text: str) -> None:
    assert find(text, "contract.first_refusal") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "During the Term and for a period of one (1) year thereafter, neither party shall "
            "solicit or hire any employee of the other party.",
            NonSolicitValue(("staff",), "both", after_end=True, length=years(1)),
        ),
        (
            "During the Term, Birch shall not solicit any customer of Alder.",
            NonSolicitValue(("customers",), "one"),
        ),
        (
            "Birch shall not induce any employee to leave Alder, or solicit any client of Alder.",
            NonSolicitValue(("staff", "customers"), "one"),
        ),
    ],
)
def test_non_solicit(text: str, value: NonSolicitValue) -> None:
    [ban] = find(text, "contract.non_solicit")
    assert ban.value == value


@pytest.mark.parametrize(
    "text",
    [
        "This Section shall not prevent Alder from soliciting employees by general advertising.",
        "Birch shall not solicit proxies from the shareholders or officers of Alder.",
        "Birch shall not employ any person who has been convicted of fraud.",
        "Birch shall solicit orders from customers in the Territory.",
    ],
)
def test_not_a_non_solicit(text: str) -> None:
    assert find(text, "contract.non_solicit") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Alder warrants that the Products will be free from defects in materials for a period "
            "of one (1) year from delivery.",
            years(1),
        ),
        ("The warranty period for the Software is ninety (90) days.", days(90)),
    ],
)
def test_warranty_period(text: str, value: DurationValue) -> None:
    [lasts] = find(text, "contract.warranty_period")
    assert lasts.value == value
    assert [part.role for part in lasts.parts] == ["time"]


@pytest.mark.parametrize(
    "text",
    [
        "The representations and warranties shall survive the Closing for a period of two years.",
        "Alder may terminate this Agreement if a breach of warranty is not cured within 30 days.",
        "Alder warrants that the Products will conform to the Specifications.",
        "The warrants to purchase shares may be exercised for a period of five years.",
    ],
)
def test_not_a_warranty_period(text: str) -> None:
    assert find(text, "contract.warranty_period") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Birch may terminate this Agreement on thirty days notice if Alder undergoes a "
            "Change of Control.",
            ChangeOfControlValue("ends", "one"),
        ),
        (
            "A change of control of Alder shall be deemed an assignment of this Agreement.",
            ChangeOfControlValue("transfer", "one"),
        ),
        (
            "Either party may assign this Agreement in a change of control without the consent "
            "of the other.",
            ChangeOfControlValue("allowed", "both"),
        ),
        (
            "Alder shall notify Birch within ten days of any change in ownership of Alder.",
            ChangeOfControlValue("notice", "one"),
        ),
        (
            "Birch may terminate this Agreement if Alder sells all or substantially all of its "
            "assets.",
            ChangeOfControlValue("ends", "one"),
        ),
    ],
)
def test_change_of_control(text: str, value: ChangeOfControlValue) -> None:
    assert one(text, "contract.change_of_control").value == value


@pytest.mark.parametrize(
    "text",
    [
        "Alder shall change the control system of the plant and test it within thirty days.",
        "Alder may assign this Agreement in a merger without the consent of Birch.",
        # only the name of a paper, or the end of something else
        "Alder and Birch end their earlier Change in Control Severance Agreement on this day.",
        "This letter terminates by itself if the Merger Agreement is terminated under its terms.",
        "The Consultant receives 1,000 shares on closing of the Merger unless terminated earlier.",
    ],
)
def test_no_change_of_control(text: str) -> None:
    assert find(text, "contract.change_of_control") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Alder shall not, during the term of this Agreement or after its termination, contest "
            "the validity of the Marks.",
            NoChallengeValue("contest", "one", after_end=True),
        ),
        (
            "Neither party shall challenge the other's ownership of its trademarks.",
            NoChallengeValue("contest", "both"),
        ),
        (
            "Alder agrees not to bring any claim or suit against Birch about the patents.",
            NoChallengeValue("sue", "one"),
        ),
        (
            "Alder hereby releases and discharges Birch from any and all claims about the work.",
            NoChallengeValue("release", "one"),
        ),
    ],
)
def test_no_challenge(text: str, value: NoChallengeValue) -> None:
    assert one(text, "contract.no_challenge").value == value


@pytest.mark.parametrize(
    "text",
    [
        "Alder has the right but not the obligation to bring an action against any infringer.",
        "The invalidity of one provision shall not affect or impair the rights under the others.",
        "The parties waive all rights to a trial by jury for all claims under this Agreement.",
    ],
)
def test_nothing_is_given_up(text: str) -> None:
    assert find(text, "contract.no_challenge") == []


DATED = "This Agreement is dated as of June 2, 2006 between Alder Limited and Birch Inc.\n\n"


@pytest.mark.parametrize(
    ("text", "how", "count", "unit"),
    [
        (
            "Unless otherwise terminated, the Agreement shall be automatically renewed for "
            "additional one year terms.",
            "automatic",
            1,
            "year",
        ),
        (
            "After the Initial Term, this Agreement shall, unless ended under Section 9, continue "
            "in force and be automatically extended for three (3) successive five (5)-year terms.",
            "automatic",
            5,
            "year",
        ),
        (
            "Upon the end of the Term, this Agreement shall continue in effect for an additional "
            'term of six (6) months ("Renewal Term").',
            "automatic",
            6,
            "month",
        ),
        (
            "The Tenant has an option for one five (5) year renewal of this Lease.",
            "optional",
            5,
            "year",
        ),
    ],
)
def test_more_renewals(text: str, how: str, count: int, unit: str) -> None:
    value = one(DATED + text, "contract.renewal").value
    assert isinstance(value, RenewalValue)
    assert (value.how, value.length) == (how, DurationValue(Decimal(count), unit))


def test_a_choice_not_to_extend_is_no_option() -> None:
    text = (
        "Thereafter, the Term shall be continued on an at-will basis unless either party gives "
        "notice of its election not to extend the Term at least thirty (30) days prior to the date "
        "on which such extension would otherwise become effective."
    )
    value = one(DATED + text, "contract.renewal").value
    assert isinstance(value, RenewalValue)
    assert value.how == "automatic"
    assert one(DATED + text, "contract.renewal_notice").value == DurationValue(Decimal(30), "day")


@pytest.mark.parametrize(
    "text",
    [
        "This Agreement may be amended, modified, renewed or extended only by a signed paper.",
        "Headings in no way define, extend, limit or decide the scope of this Agreement.",
    ],
)
def test_changes_are_no_renewal(text: str) -> None:
    assert find(DATED + text, "contract.renewal") == []


@pytest.mark.parametrize(
    ("text", "day"),
    [
        (
            'The period during which services are provided (the "Consulting Period") shall '
            "commence on June 1, 2006 and continue for three consecutive twelve (12)-month terms.",
            DateValue(2009, 5, 31),
        ),
        ("(l) Extended Expiration Date: April 30, 2018.", DateValue(2018, 4, 30)),
    ],
)
def test_more_ends(text: str, day: DateValue) -> None:
    value = one(DATED + text, "contract.end").value
    assert isinstance(value, EndValue)
    assert value.date == day


def test_an_amended_agreement_with_a_date_has_not_ended() -> None:
    text = "This Amendment is an amendment to the December 15, 2010 Merchant Agreement."
    assert find(DATED + text, "contract.end") == []


# Each of these starts one of the rules.
PHRASES = [
    "this agreement ",
    "at the election not to extend the ",
    "the period of a b, ",
    "terminated, the merger of the ",
    "This Agreement is terminated by a change in control of the ",
    "amended, modified, ",
    "unless a b c, ",
    "the initial term ",
    "unless subject to ",
    "renew successive ",
    "the laws of the State of ",
    "AGREEMENT AND ",
    "until the end of the ",
    "effective upon the ",
    "S-K",
    "assign transfer or ",
    "this agreement may be ",
    "may terminate, ",
    "neither party ",
    "not liable loss of ",
    "without the consent of ",
    "exclusive right to ",
    "exclusive, ",
    "exclusive (",
    "shall not directly or indirectly engage in ",
    "not sell any other ",
    "neither party shall own ",
    "competing business ",
    "may audit the books ",
    "right to inspect ",
    "records available for ",
    "access to ",
    "once per ",
    "shall not sell or ",
    "shall not engage ",
    "shall not directly ",
    "may conduct ",
    "shall have access to ",
    "shall maintain insurance ",
    "insurance policy shall ",
    "hereby assigns all inventions ",
    "inventions shall be ",
    "execute assignments of patents ",
    "shall first offer ",
    "prior to offering third party ",
    "shall not solicit ",
    "neither induce nor hire ",
    "warrants for a period of ",
    "warranty ",
    "change of control ",
    "sale of all or substantially all ",
    "control of the ",
    "shall not contest ",
    "shall not challenge the validity ",
    "agrees not to bring ",
    "releases all ",
]
FOR_ONE_YEAR = "This Agreement shall remain in force for one year"
GOVERNED_BY = "governed by the laws of"
# After "for one year" the reader takes time with the cube of the length on these. Once that
# is mended, this can go.
STILL_SLOW = {"spaces", "line breaks", "tabs", "dashes", "unless a b c, "}


@pytest.fixture(scope="module")
def read_facts() -> Callable[[str], ExtractionResult]:
    """Without the triggers, which would keep the reader away from most of these texts."""
    engine = engine_for(KeyFactsExtractor(), _needs, triggers=False)
    only = [KeyFactsExtractor.spec.id]
    return lambda text: engine.extract(text, locale="en", extractors=only)


def test_time_grows_with_the_length_of_the_contract(
    read_facts: Callable[[str], ExtractionResult],
) -> None:
    check_growth(read_facts, lambda copies: f"{CONTRACT}\n" * copies, 60, "contracts", first=1)


@pytest.mark.parametrize("name", [*_HOSTILE, *PHRASES])
def test_repeated_words_do_not_make_it_slow(
    read_facts: Callable[[str], ExtractionResult], name: str
) -> None:
    unit = _HOSTILE.get(name, name)

    def repeated(start: str, size: int) -> str:
        return start + unit * (size // len(unit) + 1) + " x"

    check_growth(read_facts, lambda size: repeated("x ", size), 14_000, repr(name))
    # Some patterns are slow only after a real start. One text has both, to save time.
    starts = [GOVERNED_BY] if name in STILL_SLOW else [FOR_ONE_YEAR, GOVERNED_BY]
    check_growth(
        read_facts,
        lambda size: "\n\n".join(repeated(f"{start} ", size) for start in starts),
        5000,
        f"{name!r} after {' and '.join(map(repr, starts))}",
    )
