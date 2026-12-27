# SPDX-License-Identifier: MIT
"""A single printed royalty can sit just outside the extracted payment duty."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Query,
    ask,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
    find,
    to_markdown,
)

from .helpers import at
from .test_price_lists import _facts


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize("prefix", ["", "(a) ", "1. ", "3.2.1 ", "3.2.1. ", "\n\n(i) "])
@pytest.mark.parametrize("charge", ["5% of net sales", "£19", "$300/hr"])
def test_single_prices_keep_the_heading_and_the_base_through_a_round_trip(long, prefix, charge):
    lead = "pay Orla a commission as follows" if "%" in charge else "pay Orla as follows"
    facts = _facts(prefix + charge + ".", verb=lead, long=long)
    g = ContractGraph.from_json(build_graph(facts).to_json())
    (edge,) = g.out("n", "amount")
    assert edge.rule == "single_price"
    assert g.quote(edge.evidence[0]) == lead + ":"
    assert g.quote(edge.evidence[1]) == g.node(edge.target).label
    (result,) = find(g, Query()).matches
    (price,) = result.amounts
    expected = lead + ": " + prefix + charge
    assert price.text == expected == g.quote(price.span)
    assert not result.price_review
    assert " ".join(expected.split()) in to_markdown(find(g, Query()))
    assert cost_of_delay(g, edge.target, 4) is None


def test_the_amount_can_sit_in_a_short_numbered_subclause():
    lead = "pay an annual royalty as follows"
    row = "3.2.1 4% of the sum of NET PROCEEDS"
    facts = _facts(row + ".", verb=lead, after=" 3.3 Returns. Orla may recover $30.")
    (duty,) = facts.norms
    duty = replace(duty, action=at(facts.text, "pay an annual royalty"))
    answer = describe(build_graph(replace(facts, norms=(duty,))), "n")
    assert [p.text for p in answer.amounts] == [lead + ": " + row]
    assert any("quoted base" in note for note in answer.notes)


@pytest.mark.parametrize("verb", ["pay as follows", "pay Orla as follows", "remit as follows"])
def test_a_percentage_paired_with_a_sum_and_event_is_still_an_instalment(verb):
    facts = _facts(verb=verb)
    graph = build_graph(facts)
    assert [e.rule for e in graph.out("n", "amount")] == ["instalments"] * 4
    answer = describe(graph, "n")
    assert not answer.price_review
    assert len(answer.amounts) == 1
    assert answer.amounts[0].text == facts.text


@pytest.mark.parametrize(
    "row",
    [
        "6% of its quarterly sales",
        "Four percent (4%) of the sum of NET PROCEEDS",
        "zero percent (0%) of total gross revenue",
        "one percent (1.00%) of the purchase price",
        "£150 per month",
        "USD 250",
        "SGD 300",
    ],
)
def test_a_question_returns_the_complete_price_from_the_document(row):
    lead = "pay the Seller as follows"
    text = f"The Buyer shall {lead}:\n4.1.1. {row}. 4.2 Other terms."
    result = extract(text, locale="en")
    assert not result.issues
    graph = build_graph(facts_from_result(result))
    (answer,) = ask(graph, "How much must the Buyer pay?").matches
    (price,) = answer.amounts
    assert price.text == text[price.span.start : price.span.end] == f"{lead}:\n4.1.1. {row}"
    assert not answer.price_review


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize(
    "row",
    [
        "5% of sales or 4% of total receipts.",
        "5% of sales if approved.",
        "5% of the first $500 in sales.",
        "5% of net sales less taxes.",
        "5% of net sales. It is capped at $300.",
        "5% of net sales.\n\nIt is capped at $300.",
        "5% of sales plus VAT.",
        "5% of receipts, excluding returns.",
        "4% of a sum to be agreed.",
        "4% of invoice amounts in arrears.",
        "$50 unless waived.",
        "$50 per ticket sold.",
        "$50. Plus delivery fees.",
        "3.2.1 5% of sales. 3.2.2 4% of receipts.",
        "(a) 5% of sales.\n\n(b) 8% of fees.",
        "1. £35. 2. £10 for pickup.",
    ],
)
def test_rates_with_unknown_qualifications_or_siblings_stay_together_for_review(row, long):
    facts = _facts(row, verb="pay Orla as follows", long=long)
    graph = build_graph(facts)
    result = describe(graph, "n")
    assert not result.amounts
    assert not graph.out("n", "amount")
    assert result.price_review
    assert result.price_review.text.rstrip(".") == f"pay Orla as follows: {row}".rstrip(".")
    assert graph.quote(result.price_review.span) == result.price_review.text


@pytest.mark.parametrize(
    "row",
    [
        "Four percent (8%) of net sales.",
        "(a) 5% of net sales.\n\n(b) 3% of profit.",
        "5% of sales. It is capped at $20.",
        "10% of estimated sales.",
        "5% of gross sales plus 2% of net sales.",
    ],
)
def test_do_not_detach_one_of_several_rates_in_the_raw_text(row):
    raw = extract("The Buyer shall pay a fee as follows: " + row, locale="en")
    graph = build_graph(facts_from_result(raw))
    (answer,) = ask(graph, "How much must the Buyer pay?").matches
    assert not answer.amounts
    assert answer.price_review
    assert graph.quote(answer.price_review.span).rstrip(".").endswith(row.rstrip("."))


@pytest.mark.parametrize(
    ("lead", "row"),
    [
        ("supply services as follows", "£500."),
        ("pay Orla for sales above the threshold as follows", "5% of net sales."),
        ("pay as follows", "(b) 5% of net sales."),
        ("pay as follows", "2.1.2 5% of net sales."),
        ("pay Orla as follows", "Example: £100."),
        ("pay Orla as follows", "2.1 Returns. £100."),
        ("pay Orla as follows", "Orla may demand £100."),
        ("pay Orla as follows", "\n\nEstimated price £100."),
        ("pay Orla as follows", "\n\n£100 on delivery."),
        ("pay the fee", "As follows: £100."),
    ],
)
def test_do_not_cross_missing_items_new_actions_or_examples(lead, row):
    result = describe(build_graph(_facts(row, verb=lead)), "n")
    assert not result.amounts
    assert not result.price_review
