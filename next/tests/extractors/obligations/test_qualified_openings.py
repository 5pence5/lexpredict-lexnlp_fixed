# SPDX-License-Identifier: MIT
"""Scope unpunctuated opening phrases before reading the actor."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "opening",
    [
        "Subject to Section 3.1(b)(ii)",
        "Subject to §§ 4 and 5",
        "Subject to paragraph (a)",
        "Subject to clause 3.4 and Schedule 7",
        "Subject to prior written approval",
        "In the event that the Buyer fails to pay",
        "In the event that delivery is late",
        "Provided that payment is received",
        "Provided that the invoice is correct",
    ],
)
@pytest.mark.parametrize("actor", ["the Seller", "Acme", "Harper Tools plc", "we"])
@pytest.mark.parametrize("separator", [" ", ", "])
def test_complete_qualifier_before_a_named_actor(opening: str, actor: str, separator: str) -> None:
    text = f"{opening}{separator}{actor} may cancel the order."
    (duty,) = extract(text).norms
    assert duty.kind == "right"
    assert duty.bearer.text == actor
    assert duty.action.text == "cancel the order"
    (condition,) = duty.conditions
    assert (condition.start, condition.end, condition.text) == (0, len(opening), opening)
    for span in (duty.trigger, duty.bearer, duty.action, condition):
        assert text[span.start : span.end] == span.text


@pytest.mark.parametrize(
    "opening",
    ["Unless otherwise agreed", "Unless otherwise specified", "Unless otherwise agreed in writing"],
)
def test_an_exception_qualifies_both_acts_but_ends_at_the_new_subject(opening: str) -> None:
    result = extract(
        f"{opening} the Seller shall deliver the goods and pay the fee. "
        "The Buyer must inspect the goods."
    )
    delivery, payment, inspection = result.norms
    assert [n.action.text for n in result.norms] == [
        "deliver the goods",
        "pay the fee",
        "inspect the goods",
    ]
    for duty in (delivery, payment):
        assert duty.bearer.text == "the Seller"
        assert [p.text for p in duty.exceptions] == [opening]
    assert inspection.bearer.text == "The Buyer"
    assert not inspection.exceptions


def test_do_not_read_a_heading_after_a_list_as_a_deadline() -> None:
    text = (
        "The Seller shall: (a) deliver the goods; (b) pay tax.\n\n"
        "7 Decisions before opening\n\n"
        "7.1 Subject to clause 9 the Buyer shall pay the deposit within five days."
    )
    delivery, tax, deposit = extract(text).norms
    assert [delivery.action.text, tax.action.text] == ["deliver the goods", "pay tax"]
    assert deposit.bearer.text == "the Buyer"
    assert [p.text for p in deposit.conditions] == ["Subject to clause 9"]
    assert [p.text for p in deposit.timing] == ["within five days"]
    assert deposit.span.text.startswith("Subject to clause 9")


@pytest.mark.parametrize(
    ("actor", "kind"),
    [("the Buyer and the Agent", "right"), ("no party", "prohibition")],
)
def test_qualified_clause_keeps_groups_and_negative_subjects(actor: str, kind: str) -> None:
    text = f"3.4 Subject to Section 3.1(a) {actor} may disclose the files."
    (duty,) = extract(text).norms
    assert (duty.bearer.text, duty.kind) == (actor, kind)
    assert [p.text for p in duty.conditions] == ["Subject to Section 3.1(a)"]


@pytest.mark.parametrize(
    "opening",
    [
        "Subject to Section 3.2(a) which the Seller must review",
        "Subject to the terms on which the Seller may rely",
        "Subject to prior approval by the Seller",
        "In the event that the Seller fails to pay the Agent",
        "Provided that the Agent is paid by the Seller",
    ],
)
def test_no_extra_actor_from_a_qualifier(opening: str) -> None:
    (duty,) = extract(f"{opening}, the Buyer may cancel.").norms
    assert (duty.kind, duty.bearer.text, duty.action.text) == ("right", "the Buyer", "cancel")
    assert [p.text for p in duty.conditions] == [opening]


def test_a_passive_after_a_clause_number_does_not_name_a_bearer() -> None:
    (duty,) = extract("Subject to Section 7 the amounts must be withheld.").norms
    assert duty.bearer is None


def test_relative_words_do_not_create_a_new_rule_inside_an_object() -> None:
    text = "The Broker must name companies subject to clause 1 which the Agent shall review."
    (duty,) = extract(text).norms
    assert duty.bearer.text == "The Broker"
    assert duty.action.text == "name companies"
