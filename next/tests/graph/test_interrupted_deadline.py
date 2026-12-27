# SPDX-License-Identifier: MIT
"""A time for carrying out a duty must not become the time for its remedy."""

import pytest

from lexnext import extract
from lexnext.graph import build_graph, facts_from_result


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The grant may be recovered on demand, where: access has been denied "
            "the Customer has failed, within the period specified by the Seller "
            "to supply information requested by the Seller the application has been withdrawn.",
            ["on demand"],
        ),
        (
            "The Seller may recover the grant on demand if the Customer has failed, "
            "within 10 days, to supply the records.",
            ["on demand"],
        ),
        (
            "If the Buyer fails, within ten days, to supply the invoice, "
            "the Seller may terminate within 90 days.",
            ["90 days"],
        ),
        (
            "The grant may be recovered if the Buyer fails, within 20 days to deliver the invoice.",
            [],
        ),
    ],
)
def test_the_remedy_keeps_only_its_own_deadline(text, expected):
    result = extract(text, locale="en")
    assert not result.issues
    facts = facts_from_result(result)
    graph = build_graph(facts)
    (right,) = facts.norms
    assert right.kind == "permission"
    deadlines = [graph.node(edge.target) for edge in graph.out(right.id, "due")]
    assert [graph.quote(node.spans[0]) for node in deadlines] == expected


@pytest.mark.parametrize(
    ("terms", "due"),
    [
        ("On demand, Pike may recover the deposit.", "On demand"),
        ("Pike may on demand recover the deposit.", "on demand"),
        ("Pike may recover the deposit on demand.", "on demand"),
        ("Pike may recover the fee upon demand by Orla.", "upon demand by Orla"),
        ("If Orla defaults, Pike may recover the deposit on demand.", "on demand"),
        ("Pike may recover the deposit on demand by Orla within 30 days.", "30 days"),
    ],
)
def test_a_standalone_demand_can_time_a_right(terms, due):
    facts = facts_from_result(extract(terms, locale="en"))
    graph = build_graph(facts)
    (edge,) = graph.edges("due")
    assert graph.quote(graph.node(edge.target).spans[0]) == due
    assert not list(graph.edges("condition_time"))


@pytest.mark.parametrize(
    "terms",
    [
        "Pike may seize the car unless Orla pays on demand.",
        "Pike may recover the fee if Orla does not pay on demand.",
        "The Buyer may inspect the records upon request.",
        "The Seller shall upon request supply the goods.",
        "Orla must on demand return the signed forms.",
        "Orla shall supply the On Demand Services.",
        "The Seller must transfer its on demand products.",
    ],
)
def test_another_partys_payment_a_request_or_a_product_does_not_set_a_deadline(terms):
    facts = facts_from_result(extract(terms, locale="en"))
    assert facts.norms
    assert not list(build_graph(facts).edges("due"))


def test_asking_for_payment_does_not_make_the_requester_the_payer():
    text = (
        "This Agreement is between Orla Ltd and Pike Ltd. "
        "The fee must be paid by Orla on demand by Pike within a week."
    )
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    (payment,) = facts.norms
    assert [node.label for node in graph.targets(payment.id, "bound")] == ["Orla Ltd"]
    assert [node.label for node in graph.targets(payment.id, "if")] == ["on demand by Pike"]
    (due,) = graph.targets(payment.id, "due")
    assert graph.quote(due.spans[0]) == "a week"
