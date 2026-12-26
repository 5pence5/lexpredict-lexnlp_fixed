# SPDX-License-Identifier: MIT
"""A list can describe a decision without imposing any of the possible outcomes."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("(a)", "(b)"),
        ("(i)", "(ii)"),
        ("2.1.1", "2.1.2"),
        ("•", "•"),
    ],
)
def test_a_passive_inside_a_list_keeps_its_words(first: str, second: str) -> None:
    action = (
        f"deciding whether:\n{first} a parcel is damaged, or\n"
        f"{second} a replacement is to be ordered"
    )
    text = (
        f"Orla shall be responsible for {action} "
        "and in no event shall the Seller ship damaged goods."
    )
    decision, ban = extract(text).norms
    assert decision.bearer
    assert decision.bearer.text == "Orla"
    assert decision.action.text == text[decision.action.start : decision.action.end] == action
    assert decision.span.end == decision.action.end
    assert ban.kind == "prohibition"
    assert ban.bearer
    assert ban.bearer.text == "the Seller"
    assert ban.action.text == "ship damaged goods"


@pytest.mark.parametrize(
    "action",
    [
        "determine whether (a) the Seller shall pay or (b) the Buyer must collect the goods",
        "decide whether:\n(a) the Buyer may return the parts, or\n(b) the Seller must repair them",
        "decide whether the Seller may refund a fee or the Buyer shall ship the parcels",
        "determine whether the Buyer must pay or whether the Seller may delay delivery",
        "identify information that:\n(a) is public, or\n(b) is not required to be disclosed",
        "specify the following:\n(a) who has the records, and\n(b) what items are to be returned",
    ],
)
def test_a_decision_has_one_actor_and_one_deadline(action: str) -> None:
    text = f"Within ten days, Orla shall {action}."
    (decision,) = extract(text).norms
    assert decision.kind == "obligation"
    assert decision.bearer
    assert decision.bearer.text == "Orla"
    assert decision.action.text == action
    assert [x.text for x in decision.timing] == ["Within ten days"]


def test_a_hypothetical_payment_in_a_list_creates_no_payee() -> None:
    text = (
        "Orla shall notify the Agent whether:\n"
        "(a) the Buyer must notify the Seller, or\n"
        "(b) the Seller must pay Pike."
    )
    (decision,) = extract(text).norms
    assert decision.action.text.endswith("the Seller must pay Pike")
    assert [p.text for p in decision.counterparties] == ["the Agent"]


def test_a_condition_can_include_a_decision_between_parties() -> None:
    condition = (
        "If the parties disagree on whether:\n"
        "(a) the Seller is to pay, or\n(b) the Buyer is to receive the goods"
    )
    (duty,) = extract(f"{condition}, the Buyer shall give notice.").norms
    assert duty.action.text == "give notice"
    assert [c.text for c in duty.conditions] == [condition]


def test_another_duty_after_a_list_retains_its_own_actor() -> None:
    text = (
        "Orla shall determine whether:\n"
        "(a) the Seller may ship parcels, or\n"
        "(b) the Buyer is to collect them.\n"
        "The Seller shall retain all receipts."
    )
    decision, retention = extract(text).norms
    assert decision.action.text.endswith("the Buyer is to collect them")
    assert retention.bearer
    assert retention.bearer.text == "The Seller"
    assert retention.action.text == "retain all receipts"


def test_list_items_can_still_have_their_own_force_and_subject() -> None:
    text = (
        "The parties agree that:\n(a) the Buyer shall pay the fee, and\n"
        "(b) the Seller must give notice."
    )
    assert [(n.bearer and n.bearer.text, n.action.text) for n in extract(text).norms] == [
        ("the Buyer", "pay the fee"),
        ("the Seller", "give notice"),
    ]


def test_two_independent_instructions_keep_their_own_actors() -> None:
    text = "Orla is to deliver four boxes and Pike is to inspect them."
    assert [(n.bearer and n.bearer.text, n.action.text) for n in extract(text).norms] == [
        ("Orla", "deliver four boxes"),
        ("Pike", "inspect them"),
    ]
