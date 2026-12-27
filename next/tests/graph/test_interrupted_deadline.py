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
