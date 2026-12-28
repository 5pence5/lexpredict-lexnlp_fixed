# SPDX-License-Identifier: MIT
"""A time for carrying out a duty must not become the time for its remedy."""

import pytest

from lexnext import extract
from lexnext.graph import build_graph, facts_from_result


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
