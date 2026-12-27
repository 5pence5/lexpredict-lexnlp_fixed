# SPDX-License-Identifier: MIT
"""Distinguish an action's deadline from the dates of things it mentions."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import Deadline, Facts, Length, Query, build_graph, facts_from_result, find

from .helpers import at, norm


def linked(text):
    facts = facts_from_result(extract(text, locale="en"))
    assert facts.norms
    assert facts.deadlines
    graph = build_graph(facts)
    return [graph.node(e.target).label for e in graph.edges("due")]


@pytest.mark.parametrize(
    "order",
    [
        "report on all invoices issued after May 1, 2027",
        "file a schedule of claims arising before the Closing Date",
        "provide a list of all products sold before the date of termination",
        "pay the invoice for work done during the preceding month",
        "bill for Services performed by the Supplier during the prior month",
        "pay a royalty for each unit sold by the Supplier during each calendar month",
        "reimburse obligations incurred before the date of this Agreement",
        "report all failures that occurred during that Service Period",
        "restore the unit to the condition that existed prior to the damage",
        "return the unit in no worse condition than it was at the commencement of the Lease",
        "withdraw the request previously submitted to the Buyer on May 2, 2027",
        "issue the report with figures as of December 31, 2026",
        "report on service levels achieved during the Invoice Period",
        "supply a breakdown of KPIs measured during the review period",
        "list the milestones achieved on June 1, 2026",
        "report all targets met by the Supplier during the previous year",
        "include the number of orders during the quarter and cumulative for the year",
        "describe the quantity of notices during each period and year to date",
        "list all applications accepted by the Buyer during the Term",
        "provide details of all claims filed during the Term",
        "assume liabilities arising before and after the date of transfer",
        "pay the fee for each unit it sold during the preceding calendar month",
        "report all shipments the carrier has made during the previous year",
        "report all fees they have paid during the preceding term",
        "list agents who, under the rules, were licensed as advisers as at 1 January",
        "pay interest compounded monthly from May 1, 2027 through the Effective Date",
        "pay interest accrued after the Effective Date",
        "identify the sites that will be inspected during the following year",
        "report any items which the Tenant will remove at the end of the Lease",
        "list the equipment which the contractors will install on May 1, 2027",
        "train staff so that requests can be handled promptly",
        "train staff so that the Buyer can receive the records within ten days",
    ],
)
def test_a_date_can_describe_the_goods_or_the_work(order):
    assert not linked(f"The Seller shall {order}.")


def test_all_dates_of_prior_sales_stay_off_the_reporting_duty():
    text = "The Seller shall list the goods sold on April 1, June 1 and July 1, 2027."
    facts = facts_from_result(extract(text, locale="en"))
    assert facts.norms
    assert [d.date for d in facts.deadlines] == ["2027-04-01", "2027-06-01", "2027-07-01"]
    assert not list(build_graph(facts).edges("due"))


@pytest.mark.parametrize(
    ("order", "limit"),
    [
        ("report on the goods sold", "by July 1, 2027"),
        ("have the work done", "during the Term"),
        ("have all the goods sold", "before June 1, 2027"),
        ("ensure the goods are sold", "before June 1, 2027"),
        ("pay the costs incurred", "within 10 days of the invoice"),
        ("send a copy of the notice previously issued", "by June 1, 2027"),
        ("deliver the agreed number of books", "during the Term"),
        ("have all the targets met", "during the Term"),
        ("provide a report before and", "after the date of transfer"),
        ("have paid", "during the previous year"),
        ("pay interest monthly", "after the Effective Date"),
        ("ensure the interest is compounded monthly", "after the Effective Date"),
        ("ensure that all requests can be handled", "promptly"),
        ("require a waiver which shall be returned", "on May 1, 2027"),
        ("identify goods that will be shipped and report totals", "on May 1, 2027"),
        ("list books the Seller will publish", "by June 1, 2027"),
        ("ensure the items that will be installed are tested", "during the first month"),
    ],
)
@pytest.mark.parametrize("marked", [True, False])
def test_the_action_itself_can_still_have_a_limit(order, limit, marked):
    text = f"The Buyer shall {order} {limit}."
    start, end = at(text, limit)
    duty = norm(text, "n", text, action=order, timing=[limit] if marked else [])
    deadline = Deadline(id="d", start=start, end=end, relation=limit.split()[0])
    graph = build_graph(Facts(doc="x", text=text, norms=(duty,), deadlines=(deadline,)))
    assert [e.target for e in graph.out("n", "due")] == ["d"]


def test_limit_after_a_historical_qualifier_is_still_the_actions_deadline():
    text = (
        "The Buyer shall reimburse charges incurred before June 1, 2027, "
        "within 15 days of written request."
    )
    assert linked(text) == ["15 days of written request"]


def test_measurement_period_and_submission_deadline_in_the_same_sentence():
    text = (
        "The Seller shall report on service levels achieved during the Invoice Period "
        "by June 30, 2027."
    )
    assert linked(text) == ["by June 30, 2027"]


def test_the_tenants_planned_move_does_not_limit_the_landlords_exemption():
    text = (
        "The landlord is not responsible for repair of appliances which the tenant(s) "
        "will take with them at the end of the tenancy."
    )
    assert not linked(text)


def test_a_purpose_clause_does_not_change_the_interval_for_sending_records():
    text = (
        "The Seller must ship records within 5 days "
        "so that the Buyer may review them within 10 days."
    )
    assert linked(text) == ["5 days"]


_PERIOD = "for the period from 1 January 2027 to 30 June 2027"


@pytest.mark.parametrize(
    "payment",
    [
        "pay Pike £300 to cover maintenance",
        "pay £100, covering repair costs",
        "reimburse Pike £100 to cover rent",
        "receive a refund of fees they have paid",
    ],
)
def test_a_payment_can_cover_a_period_without_being_due_during_it(payment):
    assert not linked(f"The Buyer shall {payment} {_PERIOD}.")


@pytest.mark.parametrize("marked", [True, False])
def test_a_supplied_period_is_still_evidence_of_coverage(marked):
    action = "pay £300 to cover servicing"
    text = f"The Buyer must {action} {_PERIOD}."
    duty = norm(text, "n", text, action=action, timing=[_PERIOD] if marked else [])
    start, end = at(text, _PERIOD)
    period = Deadline(id="period", start=start, end=end, relation="during")
    graph = build_graph(Facts(doc="x", text=text, norms=(duty,), deadlines=(period,)))
    assert graph.node("period").label == _PERIOD
    assert not list(graph.edges("due"))


@pytest.mark.parametrize(
    ("words", "when"),
    [
        ("within 10 days to cover rent " + _PERIOD, "10 days"),
        ("to cover rent " + _PERIOD + " by 15 October 2026", "by 15 October 2026"),
        ("to cover rent by 30 June 2027", "by 30 June 2027"),
    ],
)
def test_the_actual_payment_deadline_survives(words, when):
    assert linked(f"The Buyer shall pay £700 {words}.") == [when]


@pytest.mark.parametrize(
    "action",
    [
        "pay £700",
        "pay £700 quarterly to cover rent",
        "pay £700 every two months to cover rent",
        "pay £700 per calendar month to cover rent",
        "pay £700 in instalments to cover rent",
        "maintain insurance to cover repairs",
    ],
)
def test_a_period_can_limit_a_series_or_a_continuing_duty(action):
    assert _PERIOD in linked(f"The Buyer shall {action} {_PERIOD}.")


@pytest.mark.parametrize("mark", [True, False])
def test_the_return_deadline_belongs_only_to_the_return_duty(mark):
    limit = "upon the expiration of this Agreement"
    phrase = f"which shall be returned together with the locks {limit}"
    text = f"The Seller shall provide the keys {phrase}."
    supply = norm(
        text,
        "supply",
        text,
        action="provide the keys",
        timing=[limit] if mark else [],
    )
    give_back = norm(text, "back", phrase, action="be returned", timing=[limit])
    start, end = at(text, limit)
    deadline = Deadline(id="d", start=start, end=end, relation="on")
    graph = build_graph(Facts(doc="x", text=text, norms=(supply, give_back), deadlines=(deadline,)))
    assert [(e.source, e.target) for e in graph.edges("due")] == [("back", "d")]


def test_an_invoice_is_itself_due_on_the_day_it_must_be_issued():
    assert linked("The invoice shall be issued on July 1, 2027.") == ["on July 1, 2027"]


@pytest.mark.parametrize(
    "item",
    [
        "invoices issued by 30 June 2027",
        "the invoices issued by the Seller on or before 30 June 2027",
        "goods shipped before 30 June 2027",
    ],
)
def test_a_date_describing_what_is_received_does_not_limit_payment(item):
    text = f"The Buyer shall pay within 30 days of receipt of {item}."
    facts = facts_from_result(extract(text, locale="en"))
    assert any(d.date == "2027-06-30" for d in facts.deadlines)
    graph = build_graph(facts)
    assert len(list(graph.edges("due"))) == 1
    assert find(graph, Query(within=Length(30, "day"))).matches
    assert not find(graph, Query(due_by=date(2027, 6, 30))).matches


@pytest.mark.parametrize(
    "order",
    [
        "issue invoices by 30 June 2027",
        "pay for work done by 30 June 2027",
        "pay within 30 days of receipt of invoices, but no later than 30 June 2027",
    ],
)
def test_an_explicit_action_deadline_still_matches_the_calendar_cutoff(order):
    facts = facts_from_result(extract(f"The Seller shall {order}.", locale="en"))
    graph = build_graph(facts)
    assert find(graph, Query(due_by=date(2027, 6, 30))).matches
    assert not find(graph, Query(due_by=date(2027, 6, 29))).matches


def test_a_warning_after_a_lost_stop_does_not_set_the_reporting_deadline():
    text = (
        "The Supplier shall provide the records detailed in Exhibit B "
        "Failure to provide the records within 10 days will constitute a breach."
    )
    facts = facts_from_result(extract(text, locale="en"))
    report, warning = facts.norms
    graph = build_graph(facts)
    assert not list(graph.out(report.id, "due"))
    assert [graph.node(e.target).label for e in graph.out(warning.id, "due")] == ["10 days"]
