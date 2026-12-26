# SPDX-License-Identifier: MIT
"""Distinguish an action's deadline from the dates of things it mentions."""

import pytest

from lexnext import extract
from lexnext.graph import Deadline, Facts, build_graph, facts_from_result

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


def test_an_invoice_is_itself_due_on_the_day_it_must_be_issued():
    assert linked("The invoice shall be issued on July 1, 2027.") == ["on July 1, 2027"]
