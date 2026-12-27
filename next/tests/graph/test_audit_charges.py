# SPDX-License-Identifier: MIT
"""An audit adjustment follows the audited payment, with any threshold intact."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

FEE = "pay Orla a monthly fee of $400"
SHARE = "pay Orla a share of its net revenues"
TEST = "If an audit shows that Pike has underpaid the monthly fee"
COSTS = "bear the cost of the audit"
REPAY = "pay to Orla the full value of the underpaid fees"


def audit(
    *,
    promise=FEE,
    test=TEST,
    action=COSTS,
    payer="Pike",
    correction=None,
    other="pay Orla a quarterly premium",
    modal="shall",
):
    fee = f"Pike must {promise}"
    extra = f"Pike shall {other}"
    result = f"{test}, {payer} {modal} {action}"
    if correction:
        result += f" and shall {correction}"
    norms = [
        duty("fee", fee, "Pike", action=promise),
        duty("other", extra, "Pike", action=other),
        duty("cost", result, payer, action=action, conditions=[test]),
    ]
    if correction:
        norms.append(duty("cure", result, payer, action=correction, conditions=[test]))
    facts = contract(f"{result}. {fee}. {extra}.", norms)
    # Point to the actor after the condition, even when the names are identical.
    bearer = at(facts.text, payer, at(facts.text, test)[1])
    updated = tuple(replace(n, bearer=bearer) if n.conditions else n for n in facts.norms)
    return saved(replace(facts, norms=updated))


@pytest.mark.parametrize(
    ("promise", "debt", "action"),
    [
        (FEE, "the monthly fee", COSTS),
        (FEE, "monthly fees", "pay the audit costs"),
        (FEE, "the monthly fee", "pay Orla the underpaid monthly fees"),
        ("pay Orla a royalty on each sale", "royalties", "pay Orla the shortfall"),
        ("pay Orla the annual commission", "an annual commission", "cover audit expenses"),
    ],
)
def test_an_audit_can_only_charge_the_debtor_for_the_identified_sum(promise, debt, action):
    test = f"When the audit reveals that Pike underpaid {debt} by more than 5%"
    graph = audit(promise=promise, test=test, action=action)
    (edge,) = graph.into("cost", "on_breach")
    assert edge.source == "fee"
    assert edge.attrs == {"scope": "duty", "certain": True}
    (answer,) = describe(graph, "fee").consequences
    assert answer.stated
    assert [q.text for q in answer.why] == [test, f"Pike must {promise}"]
    assert not describe(graph, "other").consequences


@pytest.mark.parametrize(
    "changes",
    [
        {"test": TEST.replace("has", "has not")},
        {"test": TEST.replace("has", "never")},
        {"test": TEST.replace("Pike", "Orla")},
        {"test": TEST.replace("Pike", "a retailer")},
        {"test": TEST.replace("monthly", "annual")},
        {"test": TEST + " to another vendor"},
        {"test": TEST + " by 5% under a different agreement"},
        {"test": TEST + " and failed to make a report"},
        {"payer": "Orla"},
        {"modal": "shall not"},
        {"action": "pay Pike the shortfall"},
        {"action": "pay the fee for investigating the shortfall"},
        {"action": "pay the shortfall on the annual commission"},
        {"action": "pay the underpaid quarterly fees"},
        {"action": "pay the audit costs unless Orla objects"},
        {"promise": "pay a deposit equal to the monthly fee"},
        {"promise": "pay Orla a monthly fee deposit"},
        {"promise": "pay Orla a monthly fee under a different agreement"},
        {"other": "pay Orla a monthly fee of $100"},
    ],
)
def test_a_denial_other_fee_or_unresolved_party_cannot_establish_an_adjustment(changes):
    graph = audit(**changes)
    assert not graph.into("cost", "on_breach")
    for key in ("fee", "other"):
        assert not any(c.stated for c in describe(graph, key).consequences)


def test_a_fee_and_a_revenue_share_with_a_common_payee_are_only_a_possible_match():
    test = "Where an audit finds that Pike has underpaid fees by ten (10) percent or more"
    graph = audit(promise=SHARE, test=test, correction=REPAY, other="issue a statement")
    answers = describe(graph, "fee").consequences
    assert {c.duty for c in answers} == {"cost", "cure"}
    for answer in answers:
        assert not answer.stated
        assert not answer.certain
        assert [q.text for q in answer.why] == [test, f"Pike must {SHARE}", REPAY]


@pytest.mark.parametrize(
    ("correction", "promise", "other"),
    [
        (None, SHARE, "issue a statement"),
        (REPAY.replace("Orla", "Pike"), SHARE, "issue a statement"),
        (REPAY, "pay Orla the rent", "issue a statement"),
        (REPAY, SHARE, FEE),
    ],
)
def test_a_share_needs_a_unique_payment_and_a_correction_to_the_same_party(
    correction, promise, other
):
    test = "Where an audit finds that Pike has underpaid fees"
    graph = audit(promise=promise, test=test, correction=correction, other=other)
    assert not list(graph.edges("on_breach"))
