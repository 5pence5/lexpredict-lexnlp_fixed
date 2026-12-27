# SPDX-License-Identifier: MIT
"""A question about a service charge can be answered by a promise of free service."""

from dataclasses import replace
from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Query, ask, build_graph, facts_from_result, find
from lexnext.graph.timing import Length

from .test_graph_links import contract, duty


def result(graph, question, **kwargs):
    answer = ask(graph, question, **kwargs)
    query = Query.from_json(answer.query.to_json())
    assert find(ContractGraph.from_json(graph.to_json()), query) == answer
    return answer


@pytest.fixture(scope="module")
def services():
    text = """
MAINTENANCE AGREEMENT

This agreement is made between Orla Systems Ltd (the "Vendor"), Tern Motors Inc (the "Buyer")
and Elm Ltd (the "Sponsor").

1. UPDATES
Updates shall be delivered to the Buyer free of charge.
The Sponsor shall pay $75 for updates.
The Vendor must provide update reports free of charge.
The Buyer shall send an annual report about the cost of updates.

2. CHARGES
The Vendor may invoice the Sponsor separately for updates.
The Vendor may charge the Buyer £45 for security upgrades.
The Vendor must give the Buyer a manual free of charge if updates are requested.

3. TRAINING
The Vendor shall provide the Buyer with training at no additional cost.
The Sponsor need not pay for training.
"""
    return build_graph(facts_from_result(extract(text, locale="en")))


@pytest.mark.parametrize(
    "question",
    [
        "Are updates free?",
        "Are updates included in the subscription?",
        "Are updates included or do we pay extra?",
        "Is there an additional charge for updates?",
        "How much do updates cost?",
        "What is the price of updates?",
    ],
)
def test_pricing_and_free_delivery_belong_together(services, question):
    a = result(services, question)
    assert [m.kind for m in a.matches] == ["obligation", "obligation", "permission"]
    first, second, last = a.matches
    assert first.quote.text == "Updates shall be delivered to the Buyer free of charge"
    assert first.who == ()
    assert [amount.text for amount in second.amounts] == ["$75"]
    assert last.quote.text == "The Vendor may invoice the Sponsor separately for updates"
    for m in a.matches:
        assert m.quote.text == services.quote(m.quote.span)


def test_whoever_is_asked_to_pay_can_be_a_recipient_or_the_person_billed(services):
    buyer = next(n.id for n in services.nodes("party") if "Buyer" in n.attrs["aliases"])
    passive = result(services, "Do we need to pay separately for updates?", asked_by=buyer)
    assert not passive.matches
    (free,) = passive.unnamed
    assert free.who == ()
    assert "delivered to the Buyer" in free.quote.text
    answer = result(services, "Does the Sponsor pay extra for updates?")
    assert [m.who for m in answer.matches] == [("Elm Ltd",), ("Orla Systems Ltd",)]
    assert answer.matches[1].notes
    assert not answer.unnamed
    assert not result(services, "Does the Vendor pay extra for updates?")
    assert not result(services, "Does a Stranger pay extra for updates?")


def test_service_name_and_kind_remain_specific(services):
    (charge,) = result(services, "Does the Buyer pay extra for security upgrades?").matches
    assert charge.kind == "permission"
    assert charge.who == ("Orla Systems Ltd",)
    assert [m.text for m in charge.amounts] == ["£45"]
    assert not result(services, "Does the Sponsor pay extra for security upgrades?")
    assert not result(services, "Are priority upgrades included?")
    assert not result(services, "Are software services included?")
    answer = result(services, "Is training included under clause 3?")
    assert [m.kind for m in answer.matches] == ["obligation", "exemption"]
    assert not result(services, "Is training free under clause 1?")
    assert not result(services, "Is training free under clause 42?")


def test_each_duty_observes_the_callers_scope_and_time_filters(services):
    a = result(services, "Is training included?")
    first, second = a.matches
    query = replace(a.query, passages=(second.quote.span,))
    assert find(services, query).matches == (second,)
    query = replace(a.query, kinds=frozenset({"obligation"}))
    assert find(services, query).matches == (first,)
    assert not find(services, replace(a.query, within=Length(5, "day")))
    assert not find(services, replace(a.query, due_by=date(2031, 10, 15)))


@pytest.mark.parametrize(
    "action",
    [
        "pay a fine for maintenance",
        "pay compensation for maintenance",
        "pay damages for maintenance",
        "pay for reports on maintenance",
        "pay a cancellation fee for maintenance",
        "pay a late charge for maintenance",
        "request a refund for maintenance",
        "invoice Orla for missing maintenance",
        "provide maintenance free of defects",
        "offer maintenance free from interruptions",
        "supply maintenance reports free of charge",
        "supply manuals for maintenance at no cost",
        "provide maintenance to Orla and training free of charge",
        "provide a quote for maintenance",
        "charge Orla for late maintenance",
    ],
)
def test_another_item_or_a_different_charge_is_not_the_cost_of_the_service(action):
    rule = f"Pike shall {action}"
    graph = build_graph(contract(rule, [duty("other", rule, "Pike", action=action)]))
    answer = result(graph, "Is maintenance free?")
    assert not answer.matches
    assert not answer.unnamed


@pytest.mark.parametrize(
    ("billed", "matches"),
    [
        ("Orla", True),
        ("Orla Ltd", True),
        ("Orla Limited Partners", False),
        ("Orla Holdings", False),
        ("Orla and Pine", False),
    ],
)
def test_a_party_name_prefix_does_not_establish_the_customer(billed, matches):
    act = f"charge {billed} an extra fee for upgrades"
    rule = f"Pike may {act}"
    facts = contract(rule, [duty("fee", rule, "Pike", kind="permission", action=act)])
    answer = result(build_graph(facts), "Does Orla pay extra for upgrades?")
    assert bool(answer.matches) == matches
