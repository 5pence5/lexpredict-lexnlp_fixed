# SPDX-License-Identifier: MIT
"""Shared actors, conditions and choices in labelled lists."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.tokens import tokenize


@pytest.mark.parametrize("space", [" ", "\n", "\n\n"])
def test_a_middle_dot_starts_the_first_item_even_on_the_opening_line(space: str) -> None:
    text = (
        "The Designer shall report to the Owner and shall perform the following duties: "
        f"· review the plans;{space}· record the changes; and{space}· notify the Inspector."
    )
    report, *items = extract(text).norms
    assert [p.text for p in report.counterparties] == ["the Owner"]
    assert [item.action.text for item in items] == [
        "review the plans",
        "record the changes",
        "notify the Inspector",
    ]
    for item in items:
        assert item.label == "·"
        assert item.bearer is not None
        assert item.bearer.text == "The Designer"
        assert item.trigger.start == text.index("shall perform")
        assert item.action.text == text[item.action.start : item.action.end]
    assert not any(t.label for t in tokenize(text))


def test_a_middle_dot_in_an_expression_or_heading_is_not_a_list() -> None:
    text = "· Measurements\n\nThe Operator will use the ratio 2 · 3 in the calculation."
    assert not any(t.label for t in tokenize(text, rules=True))
    (duty,) = extract(text).norms
    assert duty.action.text == "use the ratio 2 · 3 in the calculation"


def test_listed_nouns_remain_objects() -> None:
    (duty,) = extract("The Agency shall provide: · gloves; · masks.").norms
    assert duty.action.text == "provide: · gloves; · masks"


@pytest.mark.parametrize("trigger", ["may", "shall not"])
@pytest.mark.parametrize("verb", ["take", "perform"])
@pytest.mark.parametrize("noun", ["actions", "steps", "measures"])
def test_any_of_grants_each_choice_or_forbids_each_act(trigger: str, verb: str, noun: str) -> None:
    text = (
        f"The Dealer {trigger} {verb} any of the following {noun} at any time, "
        "without the Seller's consent: (a) cancel the order; (b) issue a refund."
    )
    first, second = extract(text).norms
    assert [n.action.text for n in (first, second)] == ["cancel the order", "issue a refund"]
    for n in (first, second):
        assert n.kind == ("right" if trigger == "may" else "prohibition")
        assert n.trigger.text == trigger
        assert n.bearer is not None
        assert n.bearer.text == "The Dealer"
        assert [p.text for p in n.timing] == ["at any time"]
        assert [p.text for p in n.exceptions] == ["without the Seller's consent"]


@pytest.mark.parametrize(
    "subset", ["one", "any", "either", "one or more", "two", "at least two", "any two", "only 2"]
)
def test_a_required_subset_remains_one_choice(subset: str) -> None:
    action = (
        f"take {subset} of the following steps: (a) file the return; "
        "(b) sign the log; or (c) pay the tax"
    )
    (duty,) = extract(f"The Agent must {action}.").norms
    assert duty.kind == "obligation"
    assert duty.action.text == action


def test_all_requires_each_item() -> None:
    duties = extract(
        "The Owner must take all of the following steps: (a) notify the Agent; (b) pay the fee."
    ).norms
    assert [d.action.text for d in duties] == ["notify the Agent", "pay the fee"]


def test_an_embedded_possessive_clause_stays_with_the_instruction() -> None:
    text = (
        "The Agent may take any of the following steps upon written notice to the Owner: "
        "A. Amend the plan; B. Exercise any rights it has; C. Agree upon and adopt the reports."
    )
    duties = extract(text).norms
    assert [d.action.text for d in duties] == [
        "Amend the plan",
        "Exercise any rights it has",
        "Agree upon and adopt the reports",
    ]
    for duty in duties:
        assert [p.text for p in duty.conditions] == ["upon written notice to the Owner"]
        assert [p.text for p in duty.counterparties] == ["the Owner"]


@pytest.mark.parametrize("when", ["If", "When"])
@pytest.mark.parametrize(
    "event",
    [
        "the regulations require that notice be sent",
        "the Court orders that a record be filed",
        "the invoice is approved",
        "the work is complete",
    ],
)
@pytest.mark.parametrize("actor", ["the Tenant", "Orla", "Elm Services AG"])
def test_a_qualifying_condition_can_end_without_a_comma(when: str, event: str, actor: str) -> None:
    condition = f"{when} {event}"
    text = f"{condition} {actor} shall (a) notify the Inspector; and (b) retain a copy."
    first, second = extract(text).norms
    assert [n.action.text for n in (first, second)] == ["notify the Inspector", "retain a copy"]
    for n in (first, second):
        assert n.bearer is not None
        assert n.bearer.text == actor
        assert [p.text for p in n.conditions] == [condition]


@pytest.mark.parametrize("net", ["after taxes", "after deductions and expenses", "after offsets"])
def test_a_net_amount_does_not_create_a_deadline(net: str) -> None:
    action = f"transfer the balance, {net}"
    (duty,) = extract(f"The Buyer must {action}.").norms
    assert duty.action.text == action
    assert not duty.timing


def test_an_explicit_event_can_still_time_the_payment() -> None:
    (duty,) = extract("The Buyer must transfer the balance after taxes are deducted.").norms
    assert duty.action.text == "transfer the balance"
    assert [p.text for p in duty.timing] == ["after taxes are deducted"]


def test_a_demand_recipient_is_not_an_event() -> None:
    rights = extract(
        "The Dealer may take any of the following steps without making demand upon the Buyer: "
        "(a) cancel a request; (b) refuse an order."
    ).norms
    assert [r.action.text for r in rights] == ["cancel a request", "refuse an order"]
    assert not any(r.conditions for r in rights)
