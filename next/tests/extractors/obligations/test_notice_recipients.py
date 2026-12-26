# SPDX-License-Identifier: MIT
"""Keep the person who must receive notice even when timing leaves the action."""

import pytest

from lexnext import extract as read
from lexnext.extractors.obligations import extract
from lexnext.graph import ContractGraph, Query, build_graph, facts_from_result, find


@pytest.mark.parametrize(
    ("when", "expected"),
    [
        ("by giving the Buyer at least 30 days' written notice", ["the Buyer"]),
        ("after first giving Buyer ten (10) days advance notice", ["Buyer"]),
        ("by giving the Buyer no fewer than 20 calendar days\u2019 notice", ["the Buyer"]),
        ("upon giving to the Buyer one month's written notice", ["the Buyer"]),
        ("upon giving the Buyer forty-five days' notice", ["the Buyer"]),
        ("on giving 10 days' written notice to the Buyer", ["the Buyer"]),
        ("on the giving of thirty days' notice to the Buyer", ["the Buyer"]),
        ("upon five business days' prior written notice to Buyer", ["Buyer"]),
        ("upon written notification to Orla", ["Orla"]),
        ("immediately upon written notice to the other party", ["the other party"]),
        ("upon reasonable notice to the Lender and the Buyer", ["the Lender", "the Buyer"]),
        ("on giving thirty days' notice to Buyer and to the Agent", ["Buyer", "the Agent"]),
    ],
)
def test_recipient_is_also_named_inside_the_notice_requirement(when, expected):
    text = f"The Seller may terminate the Lease {when}."
    (duty,) = extract(text).norms
    assert duty.action.text == "terminate the Lease"
    assert [c.text for c in duty.counterparties] == expected
    assert when in [s.text for s in (*duty.conditions, *duty.timing)]
    for c in duty.counterparties:
        assert text[c.start : c.end] == c.text


def test_fronted_notice_does_not_lose_the_recipient():
    text = "On giving thirty days' notice to the Tenant, the Landlord may withdraw."
    (right,) = extract(text).norms
    assert right.bearer
    assert right.bearer.text == "the Landlord"
    assert right.counterparties[0].text == "the Tenant"
    assert right.action.text == "withdraw"


@pytest.mark.parametrize(
    "when",
    [
        "on giving Seller ten days' notice",
        "upon written notice to the Seller",
        "upon receipt of notice to the Buyer",
        "after receipt of 10 days' notice from the Buyer",
        "upon written notice to the Buyer or to the Lender",
        "upon written notice to the Buyer and the Agent or the Lender",
        "upon written notice to the Buyer's address",
        "upon written notice to terminate",
        "upon notice that the Buyer has agreed",
        "if notice to the Buyer is not acknowledged",
        "unless notice to the Buyer was withdrawn",
    ],
)
def test_unknown_alternative_or_incidental_recipient_is_not_another_counterparty(when):
    (duty,) = extract(f"The Seller may terminate {when}.").norms
    assert not duty.counterparties


def test_recipient_remains_distinct_from_somebody_paid():
    text = "Upon receipt of notice to Buyer, the Seller must pay the Lender."
    (duty,) = extract(text).norms
    assert [s.text for s in duty.counterparties] == ["the Lender"]


def test_graph_points_to_the_named_recipient_without_implying_a_payment():
    text = (
        'This Agreement is made between Halo Ltd (the "Seller") and Mira Inc (the "Buyer").\n\n'
        "The Seller may terminate the Agreement by giving the Buyer 30 days' written notice."
    )
    graph = ContractGraph.from_json(
        build_graph(facts_from_result(read(text, locale="en"))).to_json()
    )
    (edge,) = graph.edges("owed_to")
    assert graph.quote(edge.evidence[0]) == "the Buyer"
    assert graph.node(edge.target).label == "Mira Inc"
    assert not find(graph, Query(payee=edge.target)).matches
