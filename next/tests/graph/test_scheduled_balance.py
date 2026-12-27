# SPDX-License-Identifier: MIT
"""A deadline for the remaining payments in a cited schedule."""

import pytest

from lexnext import Document, extract
from lexnext.graph import ContractGraph, build_graph, describe, facts_from_result

from .test_graph_links import contract, duty


def schedule(
    *,
    promise="pay Orla the Buyout Amount",
    name="",
    event="If Pike sells the vessel",
    subject="all remaining payments",
    action="become due and payable to Orla",
    deadline="within 10 days after the sale",
    kind="obligation",
    failure="If Pike fails to pay the Buyout Amount under the payment schedule in clause 3",
    extra="",
):
    anchor = f"Pike must {promise}{name}"
    balance = f"{event}, {subject} will {action} {deadline}".strip()
    section = f"3 {anchor}. {balance}. {extra}"
    remedy = f"{failure}, Orla may reclaim the berth"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("pay", anchor, "Pike", action=promise),
            duty("due", balance, subject, action=action, conditions=[event], kind=kind),
            duty("claim", remedy, "Orla", kind="right", conditions=[failure]),
            *([duty("extra", extra, "Pike", action=promise)] if extra else []),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    return ContractGraph.from_json(build_graph(facts).to_json())


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "promise": "pay Orla the sum of £8,200",
            "name": " (the Buyout Amount)",
            "subject": "all payments remaining under the Buyout Agreement",
            "deadline": "within five (5) calendar days after the sale",
            "failure": (
                "If Pike does not pay the Buyout Amount in accordance with "
                "the payment schedule set out in clause 3"
            ),
        },
    ],
)
def test_deadline_shares_a_named_payment_promise_and_creditor(kwargs):
    graph = schedule(**kwargs)
    links = {edge.source: edge for edge in graph.into("claim", "on_breach")}
    assert set(links) == {"pay", "due"}
    edge = links["due"]
    assert edge.attrs["certain"]
    assert edge.attrs["scope"] == "clause"
    assert edge.rule == "scheduled_balance"
    quotes = [graph.quote(span) for span in edge.evidence]
    assert "clause 3" in quotes
    assert any(q.startswith("Pike must pay Orla") for q in quotes)
    assert "If Pike sells the vessel" in quotes
    # The link concerns the schedule. Stating an automatic result of a sale
    # would suppress the named payment trigger.
    (consequence,) = describe(graph, "due").consequences
    assert not consequence.stated
    assert not graph.out("due", "bound")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"promise": "pay Orla the Release Amount"},
        {"promise": "pay Orla interest on the Buyout Amount"},
        {"promise": "pay Pike the Buyout Amount"},
        {"extra": "Pike must also pay Orla the Buyout Amount"},
        {
            "failure": (
                "If Orla fails to pay the Buyout Amount under the payment schedule in clause 3"
            ),
        },
        {"failure": "If Pike fails to pay the Buyout Amount in clause 3"},
        {"failure": "If Pike fails to pay the Bid Amount under the payment schedule in clause 3"},
        {"action": "become due and payable to Pike"},
        {"action": "become due and payable to Orla and Pike"},
        {"action": "become due and payable to the broker"},
        {"event": "If Pike defaults"},
        {"event": "Upon non-payment"},
        {"event": "If Pike fails to sell the vessel"},
        {"subject": "all payments remaining under the Charter Agreement"},
        {"subject": "all other payments"},
        {"subject": "all unpaid invoices"},
        {"deadline": ""},
        {"kind": "right"},
    ],
)
def test_no_link_from_an_unrelated_balance_or_a_default_remedy(kwargs):
    graph = schedule(**kwargs)
    assert all(e.target != "claim" for e in graph.out("due", "on_breach"))


def test_remaining_payments_with_no_extracted_debtor():
    text = """Agreement between Orla Limited ("Orla") and Pike Limited ("Pike").

3. Payment obligations
Pike must pay Orla the sum of £8200 (the Buyout Amount). If Pike sells the vessel,
all remaining payments will become due and payable to Orla within 10 days after the sale.

4. Remedies
If Pike fails to pay the Buyout Amount under the payment schedule in clause 3,
Orla may reclaim the berth."""
    facts = facts_from_result(extract(Document(text), locale="en"))
    graph = build_graph(facts)
    (edge,) = [e for e in graph.edges("on_breach") if e.rule == "scheduled_balance"]
    assert not graph.out(edge.source, "bound")
    assert "remaining payments" in graph.quote(graph.node(edge.source).spans[0])
    assert "reclaim the berth" in graph.quote(graph.node(edge.target).spans[0])
