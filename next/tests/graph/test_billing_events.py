# SPDX-License-Identifier: MIT
"""The event that fixes billing can also be a condition of the duty."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import Length, Query, build_graph, facts_from_result, find

from .test_read_result import Builder, only


@pytest.mark.parametrize(
    ("order", "event"),
    [
        ("The Seller shall invoice the Buyer", "shipment of the goods"),
        ("The Contractor must submit properly formatted invoices", "achievement of each milestone"),
        ("The Contractor shall submit an invoice", "achieving the first project milestone"),
        ("The fee shall be paid", "completion of the works"),
        ("The registration fee will be payable", "signing of this Agreement"),
        ("The Buyer shall pay the Seller", "delivery"),
        ("The Company must make payment", "completion of the inspection"),
    ],
)
def test_a_billing_event_keeps_the_exact_words_of_its_condition(order, event):
    text = f"{order} upon {event}."
    facts = facts_from_result(extract(text, locale="en"))
    duty, deadline = only(facts.norms), only(facts.deadlines)
    assert only(duty.conditions) == only(duty.timing) == deadline.range
    assert text[slice(*deadline.range)] == f"upon {event}"
    assert text[slice(*deadline.trigger)] == event
    assert (deadline.relation, deadline.value, deadline.date) == ("on", None, None)
    graph = build_graph(facts)
    assert only(graph.out(duty.id, "due")).target == deadline.id
    assert not find(graph, Query(within=Length(10, "day"))).matches
    assert not find(graph, Query(due_by=date.max)).matches


@pytest.mark.parametrize(
    "text",
    [
        "Upon signing, the Buyer shall pay the deposit.",
        "Upon shipment of the Goods, the Seller shall issue an invoice to the Buyer.",
    ],
)
def test_the_event_can_also_introduce_the_duty(text):
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    match = only(find(graph, Query()).matches)
    assert only(match.deadlines).text == text.split(",")[0]


def test_a_payment_window_does_not_belong_to_the_invoice_duty():
    text = (
        "The Seller shall issue invoices to the Buyer pursuant to this Agreement "
        "upon shipment of the goods, and the Buyer shall pay within 30 days of shipment."
    )
    facts = facts_from_result(extract(text, locale="en"))
    invoice, payment = facts.norms
    graph = build_graph(facts)
    assert [q.label for q in graph.targets(invoice.id, "due")] == ["upon shipment of the goods"]
    assert [q.label for q in graph.targets(payment.id, "due")] == ["30 days of shipment"]
    assert text[slice(*invoice.action)] == "issue invoices to the Buyer pursuant to this Agreement"


@pytest.mark.parametrize(
    ("payment", "expected"),
    [
        ("pay within 30 days of receipt", "30 days of receipt"),
        ("pay by 31 December 2027", "by 31 December 2027"),
        ("pay the deposit", "Upon shipment"),
    ],
)
def test_an_inherited_condition_does_not_add_a_second_payment_time(payment, expected):
    text = f"Upon shipment, the Seller shall issue an invoice and the Buyer shall {payment}."
    facts = facts_from_result(extract(text, locale="en"))
    invoice, pay = sorted(facts.norms, key=lambda n: n.action)
    graph = build_graph(facts)
    assert only(graph.targets(invoice.id, "due")).label == "Upon shipment"
    assert only(graph.targets(pay.id, "due")).label == expected
    assert only(invoice.conditions) == only(pay.conditions) == (0, len("Upon shipment"))


def test_the_first_billing_action_keeps_its_own_event_and_promptness():
    text = "Upon shipment, the Seller shall issue an invoice immediately."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    assert {q.text for q in only(find(graph, Query()).matches).deadlines} == {
        "Upon shipment",
        "immediately",
    }


@pytest.mark.parametrize(
    "order",
    [
        "inspect the goods upon delivery",
        "arrange insurance upon shipment of the goods",
        "pay upon receipt of the invoice",
        "pay upon termination",
        "pay attention upon completion of the test",
        "send payment forms upon completion of the loan",
        "submit an invoice summary upon completion",
        "submit a payment request upon completion of each milestone",
        "pay an invoice submitted upon shipment of the goods",
        "pay upon delivery of the 30-day notice",
        "pay upon completion of the 30 day inspection",
        "issue invoices upon shipment of the goods ordered on May 1, 2027",
        "pay upon execution of the contract dated 1 June 2027",
    ],
)
def test_a_condition_or_embedded_time_need_not_set_a_billing_deadline(order):
    text = f"The Seller shall {order}."
    facts = facts_from_result(extract(text, locale="en"))
    assert facts.norms
    assert not list(build_graph(facts).edges("due"))


@pytest.mark.parametrize("modal", ["may", "shall not"])
def test_a_payment_permission_or_ban_does_not_schedule_the_payment(modal):
    facts = facts_from_result(extract(f"The Buyer {modal} pay upon delivery.", locale="en"))
    assert facts.norms
    assert not list(build_graph(facts).edges("due"))


def test_a_billing_event_already_marked_as_timing_is_not_duplicated():
    when = "upon shipment of the Goods"
    b = Builder(f"The Seller must issue invoices {when}.")
    b.add("obligation", b.text[:-1], action="issue invoices", condition=when, timing=when)
    facts = b.facts()
    assert only(only(facts.norms).timing) == only(facts.deadlines).range
