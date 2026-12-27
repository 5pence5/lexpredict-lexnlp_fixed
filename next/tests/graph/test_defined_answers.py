# SPDX-License-Identifier: MIT
"""When an answer may state a consequence through a defined term."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .test_defined_failures import DEFAULT, NONDELIVERY, defined
from .test_duty_terms import DATE, charges, protected, saved
from .test_graph_links import contract, duty

TRIGGER = "Upon a Payment Default"


def default(action="terminate this lease"):
    return defined(f"{TRIGGER}, Orla may {action}", condition=TRIGGER)


def supply(definition=NONDELIVERY):
    upon = "If a Supply Failure occurs"
    return defined(
        f"{upon}, Orla may suspend service",
        condition=upon,
        definitions=(("Supply Failure", definition),),
    )


@pytest.mark.parametrize(
    ("make", "duty_id", "result"),
    [
        (charges, "invoice", "claim"),
        (protected, "sign", "result"),
        (protected, "destroy", "result"),
        (supply, "report", "result"),
        (default, "monthly", "result"),
    ],
)
def test_an_explicit_definition_can_be_stated_but_never_overrides_a_review(make, duty_id, result):
    graph = saved(make())
    (item,) = describe(graph, duty_id).consequences
    assert item.duty == result
    assert item.stated
    assert item.rule == "names_duty"
    assert tuple(q.span for q in item.why) == graph.out(duty_id, "on_breach")[0].evidence
    for reply in (False, None, True):
        match = describe(graph, duty_id, confirm=lambda _, reply=reply: reply)
        (reviewed,) = [c for c in match.consequences if c.duty == result]
        assert reviewed.confirmed is reply
        assert reviewed.stated is (reply is True)


def test_the_event_itself_is_not_a_second_remedy():
    graph = saved(default())
    (item,) = describe(graph, "monthly").consequences
    assert [q.text for q in item.why] == [DEFAULT, "clause 2", TRIGGER]
    assert item.quote.text == f"{TRIGGER}, Orla may terminate this lease"
    assert not any(c.stated for c in describe(graph, "fee").consequences)


def test_a_shared_heading_without_a_matching_act_is_only_a_passage_to_check():
    other = NONDELIVERY.replace("deliver the meter readings", "deliver an invoice")
    graph = saved(supply(other))
    assert not any(c.stated for c in describe(graph, "report").consequences)


@pytest.mark.parametrize(
    "action",
    [
        "issue a notice of the default",
        "have a right to cure the default",
        "not terminate this lease",
        "terminate this lease unless Pike pays",
        "terminate this lease subject to the approval of the court",
    ],
)
def test_procedure_denial_and_qualification_cannot_assert_a_grant(action):
    assert not any(c.stated for c in describe(saved(default(action)), "monthly").consequences)


def test_unidentified_debtors_cannot_be_treated_as_the_payer_named_in_the_definition():
    facts = charges(date=DATE.replace("Pike", "Zora"))
    assert not any(c.stated for c in describe(saved(facts), "invoice").consequences)
    facts = default()
    monthly, *rest = facts.norms
    anonymous = replace(facts, norms=(replace(monthly, bearer=None), *rest))
    assert not any(c.stated for c in describe(saved(anonymous), "monthly").consequences)


def test_a_detached_action_with_a_missing_default_condition_is_not_stated():
    facts = default()
    *rest, remedy = facts.norms
    action = facts.text.index("Orla may terminate")
    partial = replace(facts, norms=(*rest, replace(remedy, start=action)))
    graph = saved(partial)
    (item,) = describe(graph, "monthly").consequences
    assert item.duty == "result"
    assert not item.stated
    assert item.why[-1].text == TRIGGER


def test_a_defined_sum_does_not_accelerate_a_different_payment_in_the_same_clause():
    charge = "Pike shall pay Orla $200 (the Service Charge)"
    rent = "Pike shall pay rent"
    clause = f"1 {charge}. {rent}."
    meaning = (
        "If Pike fails to pay the Service Charge as provided in the payment schedule "
        "set out in clause 1, this is a Payment Default"
    )
    cure = "If Pike fails to cure the Payment Default in five days, an Uncured Default occurs"
    after = "In the event of an Uncured Default"
    result = f"{after}, Orla may accelerate the balance"
    facts = contract(
        f"{clause} 2 {meaning}. 3 {cure}. 4 {result}.",
        [
            duty("charge", charge, "Pike", action="pay Orla $200"),
            duty("rent", rent, "Pike", action="pay rent"),
            duty("result", result, "Orla", kind="right", conditions=[after]),
        ],
        clauses=[("1", clause), ("2", f"2 {meaning}."), ("3", f"3 {cure}."), ("4", f"4 {result}.")],
        terms=[("Payment Default", meaning), ("Uncured Default", cure)],
        refs=[("clause 1", "c1")],
    )
    graph = saved(facts)
    (item,) = [c for c in describe(graph, "charge").consequences if c.stated]
    assert item.duty == "result"
    assert [q.text for q in item.why] == [f"2 {meaning}", "clause 1", f"3 {cure}", after]
    assert [q.clause for q in item.why] == ["2", "2", "3", "4"]
    assert not any(c.stated for c in describe(graph, "rent").consequences)
